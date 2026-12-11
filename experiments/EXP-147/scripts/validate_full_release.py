#!/usr/bin/env python3
"""Pre-release full public-API validation for EXP-147 v2 promotion to main."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


REPO = Path("/public/home/zhangkewei/zr")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments/EXP-144/scripts"))
sys.path.insert(0, str(REPO / "experiments/EXP-129/scripts"))

from tools.workspace_manager import manager as mgr
import cc_dispatch


OFFICIAL_INSTALL = REPO / "experiments/EXP-096/artifacts/install/install-exp096-official"
OFFICIAL_LIB_SHA = "3a8f9b03c069b3ff6c3a2ff93d4a90028ad1c248c01c6db34f99a4d84038cea5"
CANDIDATE_INSTALL = REPO / "experiments/EXP-147/artifacts/install/EXP-147-odd-k1-coalesce-v2-build-20261210"
CANDIDATE_LIB_SHA = "2f72c57f9e18b4a16bbb99ec75411e05ff011186123b783fd6c0f40700734d98"
IDENTITY_BIN = REPO / "experiments/EXP-139/artifacts/build/measurement/EXP-139-cc-precision-performance-built-20261119/device_identity"
CPP_SRC = REPO / "experiments/EXP-144/scripts/full_release_guard_exp144.cpp"
COMPILER = Path("/public/software/compiler/dtk-26.04/bin/hipcc")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def build_guard_binary(install_dir: Path, expected_sha: str, out_bin: Path, log_path: Path, base_env: dict) -> tuple[dict, str]:
    lib_path = (install_dir / "lib/librocfft.so.0.1").resolve()
    actual_sha = sha256(lib_path)
    if actual_sha != expected_sha:
        raise RuntimeError(f"Library SHA mismatch for {lib_path}: {actual_sha} != {expected_sha}")

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(COMPILER),
        "-std=c++17",
        "-O2",
        "--offload-arch=gfx936",
        f"-I{install_dir / 'include'}",
        str(CPP_SRC),
        f"-L{lib_path.parent}",
        f"-Wl,-rpath,{lib_path.parent}",
        "-lrocfft",
        "-o",
        str(out_bin),
    ]
    env = dict(base_env)
    env["LD_LIBRARY_PATH"] = f"{lib_path.parent}:{env.get('LD_LIBRARY_PATH', '')}"
    with log_path.open("w", encoding="utf-8") as logf:
        subprocess.run(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, check=True, timeout=180)

    ldd_out = subprocess.check_output(["ldd", str(out_bin)], env=env, text=True)
    loaded = {
        Path(line.split("=>")[-1].split()[0]).resolve()
        for line in ldd_out.splitlines()
        if "librocfft.so" in line
    }
    if loaded != {lib_path}:
        raise RuntimeError(f"ldd bound wrong librocfft for {out_bin}: {loaded} != {lib_path}")
    return {"install": str(install_dir), "library": str(lib_path), "library_sha256": actual_sha}, str(lib_path.parent)


def make_matrix():
    cases = []

    def add(cid, func, dims, placement="notinplace", batch=1, stride=1, scale=1.0, cb="none", pat="dense", group=""):
        cases.append({
            "case_id": cid,
            "group": group,
            "func": func,
            "dims": str(dims),
            "placement": placement,
            "batch": batch,
            "stride": stride,
            "scale": scale,
            "callbacks": cb,
            "pattern": pat,
        })

    # 1. Even CC fused DP representative + patterns
    for n in (65536, 102400, 131072, 262144, 524288, 1048576):
        for fn in ("d2z", "z2d"):
            add(f"cc_{fn}_{n}_dense", fn, n, pat="dense", group="even_cc")
    for n in (65536, 102400):
        for fn in ("d2z", "z2d"):
            for pat in ("endpoint", "midpoint", "tail"):
                add(f"cc_{fn}_{n}_{pat}", fn, n, pat=pat, group="even_cc_pattern")

    # 2. Even TRTRT + role8 interleaved DP representative + patterns
    for n in (72000, 251328, 315000, 449820, 468180, 720000):
        for fn in ("d2z", "z2d"):
            add(f"even_trtrt_{fn}_{n}_dense", fn, n, pat="dense", group="even_trtrt")
    for fn in ("d2z", "z2d"):
        for pat in ("endpoint", "midpoint", "tail"):
            add(f"even_trtrt_{fn}_251328_{pat}", fn, 251328, pat=pat, group="even_trtrt_pattern")

    # 3. Odd Level-2 half-spectrum TRTRT DP representative + patterns
    for n in (14625, 28561, 32805, 65625, 83521, 117649, 390625, 531441):
        for fn in ("d2z", "z2d"):
            add(f"odd_trtrt_{fn}_{n}_dense", fn, n, pat="dense", group="odd_trtrt")
    for n in (28561, 83521):
        for fn in ("d2z", "z2d"):
            for pat in ("endpoint", "midpoint", "tail"):
                add(f"odd_trtrt_{fn}_{n}_{pat}", fn, n, pat=pat, group="odd_trtrt_pattern")

    # 4. Complex z2z (radix 5/7/10/11/13/17 & pow2/leaf-map)
    for n in (65536, 83521, 161051, 177147, 262144, 371293, 1048576):
        for fn in ("z2z_fwd", "z2z_inv"):
            add(f"cplx_{fn}_{n}", fn, n, group="complex_z2z")

    # 5. Callbacks (load, store, both) on CC even, TRTRT even, TRTRT odd, z2z
    for n in (65536, 251328, 32805, 28561, 390625, 83521):
        for fn in ("d2z", "z2d"):
            for cb in ("load", "store", "both"):
                add(f"cb_{cb}_{fn}_{n}", fn, n, cb=cb, group="callbacks")
    for n in (65536, 83521):
        for cb in ("load", "store", "both"):
            add(f"cb_{cb}_z2z_{n}", "z2z_fwd", n, cb=cb, group="callbacks")

    # 6. Scale factors != 1 (0.5, -1.0, 0.0)
    for n in (65536, 251328, 28561, 83521):
        for fn in ("d2z", "z2d"):
            for sc in (0.5, -1.0, 0.0):
                add(f"scale_{sc}_{fn}_{n}", fn, n, scale=sc, group="scale")
    for sc in (0.5, -1.0, 0.0):
        add(f"scale_{sc}_z2z_65536", "z2z_fwd", 65536, scale=sc, group="scale")

    # 7. In-place
    for n in (65536, 251328, 28561, 83521):
        for fn in ("d2z", "z2d", "z2z_fwd"):
            add(f"inplace_{fn}_{n}", fn, n, placement="inplace", group="inplace")

    # 8. Batch = 4
    for n in (65536, 251328, 28561, 83521):
        for fn in ("d2z", "z2d", "z2z_fwd"):
            add(f"batch4_{fn}_{n}", fn, n, batch=4, group="batch")

    # 9. Non-unit stride = 2
    for n in (65536, 28561):
        for fn in ("d2z", "z2d"):
            add(f"stride2_{fn}_{n}", fn, n, stride=2, group="stride")

    # 10. Single precision fallback (r2c, c2r, c2c_fwd)
    for n in (65536, 102400, 251328, 28561, 83521, 117649):
        for fn in ("r2c", "c2r", "c2c_fwd"):
            add(f"sp_{fn}_{n}", fn, n, group="single_precision")

    # 11. Multi-dimensional 2D & 3D
    for dims in ("512x512", "169x169"):
        for fn in ("d2z", "z2d", "z2z_fwd"):
            add(f"2d_{fn}_{dims}", fn, dims, group="multi_dim")
    for fn in ("d2z", "z2d", "z2z_fwd"):
        add(f"3d_{fn}_64x64x64", fn, "64x64x64", group="multi_dim")

    # 12. Small / Prime / Boundary non-fused fallbacks
    for n in (2, 3, 15, 16, 17, 1024, 4096, 4913, 19683, 65535, 65537, 100003):
        for fn in ("d2z", "z2d", "z2z_fwd"):
            add(f"boundary_{fn}_{n}", fn, n, group="boundary_fallback")

    # 13. EXP-147 TRTRT Stockham solution_map leaves (< 2^22)
    for n in (354025, 1890625, 3705625, 3195731):
        for fn in ("d2z", "z2d"):
            add(f"odd_tuned_{fn}_{n}_dense", fn, n, pat="dense", group="exp147_odd_tuned")

    # 14. EXP-145/147 Large Odd Real >= 2^22 (OddTransposePre direct & recursive + recursive without pre)
    for n in (4204629, 8751645, 10106041, 14348907):
        for fn in ("d2z", "z2d"):
            add(f"odd_large_{fn}_{n}_dense", fn, n, pat="dense", group="exp147_odd_large")
    for fn in ("d2z", "z2d"):
        for pat in ("endpoint", "midpoint", "tail"):
            add(f"odd_large_{fn}_8751645_{pat}", fn, 8751645, pat=pat, group="exp147_odd_large_pattern")

    # 15. EXP-145 v2 Large Complex Block-Row 2^22..2^24 (CC/RC, CRT, 289-col tail retention)
    for n in (4298008, 8396640, 8656128, 9828000):
        for fn in ("z2z_fwd", "z2z_inv"):
            add(f"cplx_large_{fn}_{n}", fn, n, group="exp145_complex_block_row")

    # 16. New-path Callbacks (load, store, both) on OddTransposePre direct/recursive, recursive odd, block-row z2z
    for n in (4204629, 8751645, 14348907):
        for fn in ("d2z", "z2d"):
            for cb in ("load", "store", "both"):
                add(f"cb_new_{cb}_{fn}_{n}", fn, n, cb=cb, group="exp147_callbacks")
    for cb in ("load", "store", "both"):
        add(f"cb_new_{cb}_z2z_9828000", "z2z_fwd", 9828000, cb=cb, group="exp147_callbacks")

    # 17. New-path Scale / Inplace / Batch=2 / Stride=2 / SP Fallbacks
    for sc in (0.5, -1.0, 0.0):
        for fn in ("d2z", "z2d"):
            add(f"scale_new_{sc}_{fn}_8751645", fn, 8751645, scale=sc, group="exp147_scale")
        add(f"scale_new_{sc}_z2z_9828000", "z2z_fwd", 9828000, scale=sc, group="exp147_scale")
    for n in (4204629, 8751645):
        for fn in ("d2z", "z2d"):
            add(f"inplace_new_{fn}_{n}", fn, n, placement="inplace", group="exp147_inplace")
    add("inplace_new_z2z_9828000", "z2z_fwd", 9828000, placement="inplace", group="exp147_inplace")
    for fn in ("d2z", "z2d"):
        add(f"batch2_new_{fn}_8751645", fn, 8751645, batch=2, group="exp147_batch")
    add("batch2_new_z2z_9828000", "z2z_fwd", 9828000, batch=2, group="exp147_batch")
    for fn in ("d2z", "z2d"):
        add(f"stride2_new_{fn}_4204629", fn, 4204629, stride=2, group="exp147_stride")
    for fn in ("r2c", "c2r"):
        add(f"sp_new_{fn}_8751645", fn, 8751645, group="exp147_single_precision")
    add("sp_new_c2c_9828000", "c2c_fwd", 9828000, group="exp147_single_precision")

    return cases


def write_manifest(cases: list[dict], path: Path):
    lines = []
    for c in cases:
        lines.append(
            "\t".join([
                c["case_id"],
                c["func"],
                c["dims"],
                c["placement"],
                str(c["batch"]),
                str(c["stride"]),
                repr(c["scale"]),
                c["callbacks"],
                c["pattern"],
            ])
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_batch(binary: Path, lib_dir: str, rtc_cache: Path, manifest: Path, mode: str, ref_dir: Path, base_env: dict) -> dict:
    env = dict(base_env)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    env.pop("ROCFFT_RTC_CACHE_READ_DISABLE", None)
    env.pop("ROCFFT_RTC_CACHE_WRITE_DISABLE", None)
    env["ROCFFT_RTC_CACHE_PATH"] = str(rtc_cache)
    cmd = [
        str(binary),
        "--batch",
        str(manifest),
        "--mode",
        mode,
        "--ref-dir",
        str(ref_dir),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=2400)
    results = {}
    summary = None
    for line in proc.stdout.splitlines():
        if line.startswith("FULL_RELEASE_CASE "):
            obj = json.loads(line.removeprefix("FULL_RELEASE_CASE "))
            results[obj["case_id"]] = obj
        elif line.startswith("FULL_RELEASE_SUMMARY "):
            summary = json.loads(line.removeprefix("FULL_RELEASE_SUMMARY "))
    if summary is None:
        raise RuntimeError(
            f"Missing summary from {binary} ({mode}), rc={proc.returncode}, stderr={proc.stderr[-1000:]}"
        )
    return {"returncode": proc.returncode, "results": results, "summary": summary, "stderr": proc.stderr}


def check_dispatch_cases(cand_bin: Path, cand_lib_dir: str, trace_root: Path, rtc_cache: Path, base_env: dict) -> list[dict]:
    dispatch_specs = [
        {"N": 65536, "func": "d2z_1d", "rule": "even_cc_fused"},
        {"N": 65536, "func": "z2d_1d", "rule": "even_cc_fused"},
        {"N": 251328, "func": "d2z_1d", "rule": "even_trtrt_role8_interleaved"},
        {"N": 468180, "func": "d2z_1d", "rule": "even_trtrt_role8_interleaved"},
        {"N": 251328, "func": "z2d_1d", "rule": "even_trtrt_no_interleaved"},
        {"N": 28561, "func": "d2z_1d", "rule": "odd_trtrt_4kernels"},
        {"N": 28561, "func": "z2d_1d", "rule": "odd_trtrt_4kernels"},
        {"N": 390625, "func": "d2z_1d", "rule": "odd_trtrt_4kernels"},
        {"N": 390625, "func": "z2d_1d", "rule": "odd_trtrt_4kernels"},
        {"N": 83521, "func": "d2z_1d", "rule": "odd_cc_guard_no_trtrt_odd"},
        {"N": 83521, "func": "z2d_1d", "rule": "odd_cc_guard_no_trtrt_odd"},
        {"N": 19683, "func": "d2z_1d", "rule": "odd_cc_guard_no_trtrt_odd"},
        {"N": 4913, "func": "d2z_1d", "rule": "odd_cc_guard_no_trtrt_odd"},
        {"N": 8751645, "func": "d2z_1d", "rule": "odd_pre_direct_2401_tuned"},
        {"N": 8751645, "func": "z2d_1d", "rule": "odd_pre_direct_2401_tuned"},
        {"N": 14348907, "func": "d2z_1d", "rule": "odd_pre_recursive"},
        {"N": 14348907, "func": "z2d_1d", "rule": "odd_pre_recursive"},
        {"N": 10106041, "func": "d2z_1d", "rule": "odd_recursive_no_pre"},
        {"N": 10106041, "func": "z2d_1d", "rule": "odd_recursive_no_pre"},
        {"N": 9828000, "func": "z2z_1d", "rule": "complex_block_row_crt"},
        {"N": 8396640, "func": "z2z_1d", "rule": "complex_block_row_cc_rc"},
    ]
    hipprof = Path(mgr.DTK) / "bin/hipprof"
    out_records = []
    for spec in dispatch_specs:
        n, fn, rule = spec["N"], spec["func"], spec["rule"]
        folder = trace_root / f"{n}_{fn}"
        (folder / "prof-data").mkdir(parents=True, exist_ok=True)
        plan_path = folder / "plan.txt"
        env = dict(base_env)
        env["LD_LIBRARY_PATH"] = f"{cand_lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
        env.pop("ROCFFT_RTC_CACHE_READ_DISABLE", None)
        env.pop("ROCFFT_RTC_CACHE_WRITE_DISABLE", None)
        env["ROCFFT_RTC_CACHE_PATH"] = str(rtc_cache)
        env["ROCFFT_LAYER"] = "8"
        env["ROCFFT_LOG_PLAN_PATH"] = str(plan_path)
        cmd = [
            str(hipprof),
            "--hip-trace",
            "--trace-args",
            "--output-type",
            "0",
            "-o",
            str(folder / "trace"),
            "-d",
            str(folder / "prof-data"),
            str(cand_bin),
            "--single",
            str(n),
            fn,
        ]
        log_path = folder / "hipprof.log"
        proc = subprocess.run(cmd, env=env, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
        log_path.write_text(proc.stdout, encoding="utf-8")
        rec = {"N": n, "func": fn, "rule": rule, "returncode": proc.returncode, "ok": False}
        try:
            if proc.returncode != 0:
                raise RuntimeError(f"hipprof exited {proc.returncode}")
            trace = json.loads((folder / "trace.json").read_text(encoding="utf-8"))
            plan_txt = plan_path.read_text(encoding="utf-8")
            planned = {
                row
                for block in re.findall(r"GridParams\n(.*?)End GridParams", plan_txt, re.S)
                for row in cc_dispatch._plan_grid(block)
            }
            if not planned:
                raise RuntimeError("Missing planned GridParams")
            kernels = []
            for ev in trace["traceEvents"]:
                if ev.get("cat") != "HIPOPS":
                    continue
                name = ev["name"]
                if name.startswith(("fft_rtc_", "transpose_rtc_", "real_", "r2c_", "c2r_", "c2herm_", "herm2c_")) or "real2complex" in name or "complex2real" in name or "copy_" in name:
                    kernels.append(name)
            if not kernels:
                raise RuntimeError("No FFT kernel events found")
            joined = " | ".join(kernels)
            for copy_bad in ("copy_r_to_cmplx", "copy_cmplx_to_herm", "copy_herm_to_cmplx", "copy_cmplx_to_r"):
                if copy_bad in joined:
                    raise RuntimeError(f"Unexpected copy kernel {copy_bad}: {kernels}")
            if rule != "odd_cc_guard_no_trtrt_odd":
                for copy_bad in ("r2c_copy_rtc", "c2herm_copy_rtc", "herm2c_copy_rtc", "c2r_copy_rtc"):
                    if copy_bad in joined:
                        raise RuntimeError(f"Unexpected copy kernel {copy_bad}: {kernels}")
            if rule == "even_cc_fused":
                if any("real2complex" in k or "complex2real" in k for k in kernels):
                    raise RuntimeError(f"Unexpected standalone real/complex bridge: {kernels}")
                if not any(k.startswith("fft_rtc_") for k in kernels):
                    raise RuntimeError(f"Expected fused fft_rtc kernel: {kernels}")
            elif rule == "even_trtrt_role8_interleaved":
                if not any("_trtrt_real" in k for k in kernels):
                    raise RuntimeError(f"Missing _trtrt_real: {kernels}")
                if not any("_interleaved_first_pass" in k for k in kernels):
                    raise RuntimeError(f"Missing _interleaved_first_pass on role8 d2z: {kernels}")
            elif rule == "even_trtrt_no_interleaved":
                if not any("_trtrt_real" in k for k in kernels):
                    raise RuntimeError(f"Missing _trtrt_real: {kernels}")
                if any("_interleaved_first_pass" in k for k in kernels):
                    raise RuntimeError(f"Unexpected _interleaved_first_pass on z2d: {kernels}")
            elif rule == "odd_trtrt_4kernels":
                if len(kernels) != 4:
                    raise RuntimeError(f"Expected 4 kernels for odd_trtrt, got {len(kernels)}: {kernels}")
                for tag in ("_trtrt_real_odd_v1_role12_", "_trtrt_real_odd_v1_role13_", "_trtrt_real_odd_v1_role14_"):
                    if not any(tag in k for k in kernels):
                        raise RuntimeError(f"Missing {tag} in {kernels}")
                plain_sbrr = [k for k in kernels if k.startswith("fft_rtc_") and "_trtrt_real" not in k]
                if len(plain_sbrr) != 1:
                    raise RuntimeError(f"Expected 1 plain SBRR kernel: {kernels}")
            elif rule == "odd_cc_guard_no_trtrt_odd":
                if any("_trtrt_real_odd_v1" in k for k in kernels):
                    raise RuntimeError(f"Unexpected _trtrt_real_odd_v1 in CC guard case: {kernels}")
            elif rule == "odd_pre_direct_2401_tuned":
                for tag in ("_trtrt_real_odd_v1_role15_", "_trtrt_real_odd_v1_role13_", "_trtrt_real_odd_v1_role14_"):
                    if not any(tag in k for k in kernels):
                        raise RuntimeError(f"Missing {tag} in {kernels}")
                if not any("_len_2401_" in k and "_wgs_343_tpt_343_" in k for k in kernels):
                    raise RuntimeError(f"Missing solution_map 2401 wgs_343_tpt_343 in {kernels}")
            elif rule == "odd_pre_recursive":
                for tag in ("_trtrt_real_odd_v1_role15_", "_trtrt_real_odd_v1_role13_", "_trtrt_real_odd_v1_role14_"):
                    if not any(tag in k for k in kernels):
                        raise RuntimeError(f"Missing {tag} in {kernels}")
                if not any("_sbcc_" in k for k in kernels):
                    raise RuntimeError(f"Missing inner sbcc in recursive odd case: {kernels}")
            elif rule == "odd_recursive_no_pre":
                for tag in ("_trtrt_real_odd_v1_role13_", "_trtrt_real_odd_v1_role14_"):
                    if not any(tag in k for k in kernels):
                        raise RuntimeError(f"Missing {tag} in {kernels}")
                if any("_role15_" in k for k in kernels):
                    raise RuntimeError(f"Unexpected role15 pre-transpose in tpb>=4 case: {kernels}")
            elif rule == "complex_block_row_cc_rc":
                if not (any("_sbcc_" in k for k in kernels) and any("_sbrc_" in k for k in kernels)):
                    raise RuntimeError(f"Expected inner sbcc + sbrc: {kernels}")
            elif rule == "complex_block_row_crt":
                if not (any("_sbcc_" in k for k in kernels) and len(kernels) == 6):
                    raise RuntimeError(f"Expected 6-kernel inner sbcc CRT block-row: {kernels}")
            rec["kernels"] = kernels
            rec["ok"] = True
        except Exception as exc:
            rec["error"] = str(exc)
        out_records.append(rec)
    return out_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    shm_root = Path(f"/dev/shm/exp147_relval_{job_id}_{os.getpid()}")
    shm_root.mkdir(parents=True, exist_ok=True)

    mgr_cache = shm_root / "mgr_cache"
    mgr_cache.mkdir(parents=True, exist_ok=True)
    base_env = mgr.environment(mgr_cache)
    tmp_dir = shm_root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for k in ("TMPDIR", "TMP", "TEMP"):
        base_env[k] = str(tmp_dir)
    gpu = json.loads(subprocess.check_output([str(IDENTITY_BIN)], env=base_env, text=True, timeout=60))
    if gpu.get("count") != 1 or gpu.get("arch", "").split(":")[0] != "gfx936":
        raise RuntimeError(f"Expected one gfx936 GPU, got: {gpu}")

    report = {
        "complete": False,
        "experiment": "EXP-147",
        "job_id": job_id,
        "gpu": gpu,
        "source_commit": "739bcb993e1ccea28f357ba371967e698ae76390",
        "rocfft_source_tree": "829100b33df3874221e4a9f48a3375a16f21aa93",
        "smoke": [],
        "cases": [],
        "dispatch_checks": [],
        "errors": [],
    }

    try:
        off_meta, off_lib_dir = build_guard_binary(
            OFFICIAL_INSTALL, OFFICIAL_LIB_SHA, run_dir / "bin/guard_official", run_dir / "bin/compile_official.log", base_env
        )
        cand_meta, cand_lib_dir = build_guard_binary(
            CANDIDATE_INSTALL, CANDIDATE_LIB_SHA, run_dir / "bin/guard_candidate", run_dir / "bin/compile_candidate.log", base_env
        )
        report["official_arm"] = off_meta
        report["candidate_arm"] = cand_meta

        off_rtc = shm_root / "rtc_official.db"
        cand_rtc = shm_root / "rtc_candidate.db"
        ref_dir = shm_root / "refs"
        ref_dir.mkdir(parents=True, exist_ok=True)

        # Stage 1: Smoke (3 cases, fail fast)
        smoke_cases = [
            {"case_id": "smoke_even_d2z_65536", "group": "smoke", "func": "d2z", "dims": "65536", "placement": "notinplace", "batch": 1, "stride": 1, "scale": 1.0, "callbacks": "none", "pattern": "dense"},
            {"case_id": "smoke_odd_pre_direct_z2d_8751645", "group": "smoke", "func": "z2d", "dims": "8751645", "placement": "notinplace", "batch": 1, "stride": 1, "scale": 1.0, "callbacks": "none", "pattern": "dense"},
            {"case_id": "smoke_odd_pre_rec_d2z_14348907", "group": "smoke", "func": "d2z", "dims": "14348907", "placement": "notinplace", "batch": 1, "stride": 1, "scale": 1.0, "callbacks": "none", "pattern": "dense"},
        ]
        smoke_manifest = shm_root / "smoke.tsv"
        write_manifest(smoke_cases, smoke_manifest)
        off_smoke = run_batch(run_dir / "bin/guard_official", off_lib_dir, off_rtc, smoke_manifest, "dump", ref_dir, base_env)
        if off_smoke["summary"]["failures"] != 0:
            raise RuntimeError(f"Official smoke failed: {off_smoke}")
        cand_smoke = run_batch(run_dir / "bin/guard_candidate", cand_lib_dir, cand_rtc, smoke_manifest, "verify", ref_dir, base_env)
        for c in smoke_cases:
            r = cand_smoke["results"].get(c["case_id"], {"ok": False, "error": "missing output"})
            entry = {**c, **r}
            report["smoke"].append(entry)
            if not r.get("ok"):
                report["errors"].append({"stage": "smoke", "case_id": c["case_id"], "error": r.get("error", "unknown")})
        if report["errors"]:
            raise RuntimeError("Smoke validation failed")

        # Stage 2: Full Public-API Matrix (dump official -> verify candidate, aggregate all failures)
        matrix_cases = make_matrix()
        matrix_manifest = shm_root / "matrix.tsv"
        write_manifest(matrix_cases, matrix_manifest)
        off_res = run_batch(run_dir / "bin/guard_official", off_lib_dir, off_rtc, matrix_manifest, "dump", ref_dir, base_env)
        cand_res = run_batch(run_dir / "bin/guard_candidate", cand_lib_dir, cand_rtc, matrix_manifest, "verify", ref_dir, base_env)
        for c in matrix_cases:
            cid = c["case_id"]
            orow = off_res["results"].get(cid, {"ok": False, "error": "missing official result"})
            crow = cand_res["results"].get(cid, {"ok": False, "error": "missing candidate result"})
            if not orow.get("ok"):
                err = f"official arm failed: {orow.get('error', 'unknown')}"
                report["cases"].append({**c, "ok": False, "error": err})
                report["errors"].append({"stage": "matrix_official", "case_id": cid, "error": err})
            elif not crow.get("ok"):
                err = crow.get("error", "unknown")
                report["cases"].append({**c, **crow})
                report["errors"].append({"stage": "matrix_candidate", "case_id": cid, "error": err})
            else:
                report["cases"].append({**c, **crow})

        # Stage 3: Actual GPU Path Dispatch Verification via hipprof
        dispatch_records = check_dispatch_cases(
            run_dir / "bin/guard_candidate", cand_lib_dir, shm_root / "traces", cand_rtc, base_env
        )
        report["dispatch_checks"] = dispatch_records
        for d in dispatch_records:
            if not d.get("ok"):
                report["errors"].append({"stage": "dispatch", "N": d["N"], "func": d["func"], "error": d.get("error", "unknown")})

        report["complete"] = (len(report["errors"]) == 0)
        cb_cases = [x for x in report["cases"] if x.get("callbacks", "none") != "none"]
        report["counts"] = {
            "smoke_total": len(report["smoke"]),
            "smoke_passed": sum(1 for x in report["smoke"] if x.get("ok")),
            "matrix_total": len(report["cases"]),
            "matrix_passed": sum(1 for x in report["cases"] if x.get("ok")),
            "callbacks_total": len(cb_cases),
            "callbacks_passed": sum(1 for x in cb_cases if x.get("ok")),
            "dispatch_total": len(report["dispatch_checks"]),
            "dispatch_passed": sum(1 for x in report["dispatch_checks"] if x.get("ok")),
            "error_count": len(report["errors"]),
        }
    finally:
        out_json = run_dir / "full-release-validation.json"
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        shutil.rmtree(shm_root, ignore_errors=True)

    print(json.dumps(report.get("counts", {"error_count": len(report["errors"])}), ensure_ascii=False))
    if not report["complete"]:
        print("ERRORS:", json.dumps(report["errors"], ensure_ascii=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
