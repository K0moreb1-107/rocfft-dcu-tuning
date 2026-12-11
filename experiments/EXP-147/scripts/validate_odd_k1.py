"""Check <1e-9 accuracy, gfx936 dispatch, solution_map hits, and callbacks for EXP-147."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


EXPERIMENTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENTS / "EXP-144" / "scripts"))
import validate_device as device


OFFICIAL_INSTALL = Path("/public/home/zhangkewei/zr/experiments/EXP-096/artifacts/install/install-exp096-official")
OFFICIAL_LIB_SHA = "3a8f9b03c069b3ff6c3a2ff93d4a90028ad1c248c01c6db34f99a4d84038cea5"
CALLBACK_CPP = Path("/public/home/zhangkewei/zr/experiments/EXP-144/scripts/full_release_guard_exp144.cpp")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def has_kernel(names, direction, length, suffix=""):
    prefix = f"fft_rtc_{direction}_len_{length}_"
    return any(name.startswith(prefix) and suffix in name for name in names)


def check_tuned_tokens(kernels, tuned_specs, require):
    for length_str, wgs_tpt in tuned_specs.items():
        matched = [n for n in kernels if f"_len_{length_str}_" in n]
        require(matched, f"Expected kernel for len_{length_str} in {kernels}")
        for kname in matched:
            require(wgs_tpt in kname, f"Expected tuned config {wgs_tpt} in {kname}")


def check_dispatch(case, trace):
    names = [event["name"] for event in sorted(trace["traceEvents"], key=lambda e: e.get("ts", 0))
             if event.get("cat") == "HIPOPS"]
    route = case["route"]
    require = device.mgr.require
    direction = "fwd" if case["func"] == "d2z_1d" else "back"
    kernels = [n for n in names if n.startswith(("fft_rtc_", "transpose_rtc_"))]

    if route in ("odd_pre_direct", "odd_pre_recursive"):
        require(not any(name.startswith(("r2c_copy", "herm2c_copy", "c2r_copy", "c2herm_copy"))
                        for name in names), f"Unexpected full-length real/complex copy in {names}")
        starts = [i for i, n in enumerate(kernels) if "_trtrt_real_odd_v1_role15_" in n]
        require(starts and starts[0] == 0, f"Expected OddTransposePre role15 first in {kernels}")
        require(not any("_trtrt_real_odd_v1_role12_" in n for n in kernels),
                f"Unexpected role12 when OddTransposePre active in {kernels}")
        first_len = case.get("first")
        inner_lens = case.get("inner", [])
        tuned_specs = case.get("tuned", {})
        for pos, start in enumerate(starts):
            end = starts[pos + 1] if pos + 1 < len(starts) else len(kernels)
            seq = kernels[start:end]
            require(len(seq) >= 5, f"Expected >=5 kernels per odd_pre execution, got {seq}")
            require("_trtrt_real_odd_v1_role13_" in seq[2], f"Expected role13 at index 2 in {seq}")
            require("_trtrt_real_odd_v1_role14_" in seq[-1], f"Expected role14 last in {seq}")
            k1_name = seq[1]
            require(k1_name.startswith(f"fft_rtc_{direction}_len_") and "_sbrr" in k1_name
                    and "_trtrt_real" not in k1_name,
                    f"Expected plain unit-stride SBRR K1 at index 1, got {k1_name}")
            if first_len is not None:
                require(k1_name.startswith(f"fft_rtc_{direction}_len_{first_len}_"),
                        f"Expected K1 len {first_len}, got {k1_name}")
            if route == "odd_pre_direct":
                require(len(seq) == 5, f"Expected 5 kernels for odd_pre_direct, got {seq}")
                require(seq[3].startswith(f"fft_rtc_{direction}_len_") and "_sbrr" in seq[3],
                        f"Expected plain SBRR K3, got {seq[3]}")
            else:
                require(len(seq) > 5, f"Expected >5 kernels for odd_pre_recursive, got {seq}")
                for length in inner_lens:
                    require(has_kernel(seq[3:-1], direction, length),
                            f"Missing interior row length {length} in {seq}")
            check_tuned_tokens(seq, tuned_specs, require)
    elif route in ("odd_direct_tuned", "odd_tpb_control"):
        require(not any("_trtrt_real_odd_v1_role15_" in n for n in kernels),
                f"Unexpected role15 in {route}: {kernels}")
        starts = [i for i, n in enumerate(kernels) if "_trtrt_real_odd_v1_role12_" in n]
        require(starts and starts[0] == 0, f"Expected role12 first in {kernels}")
        first_len = case.get("first")
        tuned_specs = case.get("tuned", {})
        for pos, start in enumerate(starts):
            end = starts[pos + 1] if pos + 1 < len(starts) else len(kernels)
            seq = kernels[start:end]
            require(len(seq) >= 4 and "_trtrt_real_odd_v1_role13_" in seq[1]
                    and "_trtrt_real_odd_v1_role14_" in seq[-1],
                    f"Wrong compact stage order in {seq}")
            if route == "odd_direct_tuned":
                require(len(seq) == 4, f"Expected 4 kernels for sub-4M direct odd, got {seq}")
                check_tuned_tokens(seq, tuned_specs, require)
            elif first_len is not None:
                require(has_kernel(seq[:1], direction, first_len, "_role12_"),
                        f"Expected role12 len {first_len} in {seq}")
    elif route == "even_control":
        require(not any(name.startswith(("r2c_copy", "herm2c_copy", "c2r_copy", "c2herm_copy"))
                        for name in names), f"Unexpected copy kernel in {names}")
    elif route == "complex_control":
        require(kernels, f"Missing kernels in complex_control: {names}")
    else:
        raise RuntimeError(f"Unknown route {route}")


def build_callback_binary(compiler: str, install_dir: Path, expected_sha: str, out_bin: Path,
                          log_path: Path, base_env: dict) -> tuple[Path, dict]:
    lib_path = (install_dir / "lib/librocfft.so.0.1").resolve()
    device.mgr.require(sha256(lib_path) == expected_sha, f"Library SHA mismatch for {lib_path}")
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    inc_dir = install_dir / "include"
    cmd = [
        compiler, "-std=c++17", "-O2", "--offload-arch=gfx936",
        f"-I{inc_dir}", str(CALLBACK_CPP),
        f"-L{lib_path.parent}", f"-Wl,-rpath,{lib_path.parent}", "-lrocfft", "-o", str(out_bin),
    ]
    env = dict(base_env)
    prev_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lib_path.parent}:{prev_ld}"
    with log_path.open("w", encoding="utf-8") as logf:
        subprocess.run(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, check=True, timeout=180)
    linkage = subprocess.check_output(["ldd", str(out_bin)], env=env, text=True)
    loaded = {Path(line.split("=>")[-1].split()[0]).resolve() for line in linkage.splitlines()
              if "librocfft.so" in line}
    device.mgr.require(loaded == {lib_path}, f"Wrong librocfft loaded by callback test: {loaded}")
    return out_bin, env


def run_callback_checks(cfg: dict, built: dict, cache: Path, out: Path, base_env: dict, cb_cases: list) -> list:
    cb_root = out / "callbacks"
    ref_dir = cb_root / "ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    manifest = cb_root / "manifest.tsv"
    lines = ["# case_id func dims placement batch stride scale callbacks pattern"]
    for idx, c in enumerate(cb_cases):
        fn = "d2z" if c["func"] == "d2z_1d" else "z2d"
        c_n = c["N"]
        c_cb = c["callbacks"]
        lines.append(f"cb_{idx}_{fn}_{c_n}_{c_cb} {fn} {c_n} notinplace 1 1 1.0 {c_cb} dense")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

    compiler = cfg["build"]["compiler"]
    off_bin, off_env = build_callback_binary(compiler, OFFICIAL_INSTALL, OFFICIAL_LIB_SHA,
                                             cache / "guard_official", cb_root / "compile_official.log", base_env)
    cand_install = device.mgr.inside(built["arm"]["install"])
    cand_sha = built["arm"]["library_sha256"]
    cand_bin, cand_env = build_callback_binary(compiler, cand_install, cand_sha,
                                               cache / "guard_candidate", cb_root / "compile_candidate.log", base_env)

    dump_proc = subprocess.run([str(off_bin), "--batch", str(manifest), "--mode", "dump", "--ref-dir", str(ref_dir)],
                               env=off_env, capture_output=True, text=True, timeout=600)
    device.mgr.require(dump_proc.returncode == 0, f"Official callback dump failed: {dump_proc.stdout} {dump_proc.stderr}")

    ver_proc = subprocess.run([str(cand_bin), "--batch", str(manifest), "--mode", "verify", "--ref-dir", str(ref_dir)],
                              env=cand_env, capture_output=True, text=True, timeout=600)
    results = []
    for line in ver_proc.stdout.splitlines():
        if line.startswith("FULL_RELEASE_CASE "):
            results.append(json.loads(line.removeprefix("FULL_RELEASE_CASE ")))
    device.mgr.require(ver_proc.returncode == 0 and len(results) == len(cb_cases),
                       f"Candidate callback verify failed rc={ver_proc.returncode}: {ver_proc.stdout} {ver_proc.stderr}")
    for rec in results:
        device.mgr.require(rec.get("ok") is True and rec.get("max_err", 1.0) < 1e-9
                           and rec.get("counts_match_official") is True
                           and rec.get("input_preserved") is True,
                           f"Callback assertion failed: {rec}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "run", "build", "cache", "build-record"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    mgr = device.mgr
    cfg = mgr.load(args.config)
    spec = cfg["sbrr_validation"]
    device.checked({"path": __file__, "sha256": cfg["post_build_validation"]["sha256"]})
    device.checked(spec["driver"])
    built = device.read(mgr.inside(args.build_record))
    requested = built["plan"]["source_identity"]["requested_commit"]
    mgr.require(built["complete"] and requested == cfg["build"]["source_commit"],
                "Unexpected build provenance")
    sys.path.insert(0, str(device.checked(spec["dispatch_parser"]).parent))
    import cc_dispatch

    env = mgr.environment(args.cache)
    gpu = json.loads(subprocess.check_output([device.checked(spec["identity"])], env=env,
                                             text=True, timeout=60))
    mgr.require(gpu["count"] == 1 and gpu["arch"].split(":")[0] == cfg["gpu_arch"],
                f"Unexpected device {gpu}")
    matrix = device.read(device.checked(spec["matrix"]))
    out = mgr.inside(args.run) / "device-validation"
    out.mkdir()
    evidence = dict(complete=False, gpu=gpu, source_commit=built["arm"]["source_commit"],
                    requested_source_commit=requested, library_sha256=built["arm"]["library_sha256"],
                    smoke=[], cases=[], callbacks=[], errors=[])
    try:
        binary = device.compile_helper(cfg, built, mgr.inside(args.cache), env, out / "compile.log")
        for stage in ("smoke", "cases"):
            for case in matrix[stage]:
                c_n = case["N"]
                c_func = case["func"]
                folder = out / f"{stage}-{c_n}-{c_func}"
                result = device.run_case(binary, case, "candidate", folder, env, cc_dispatch)
                result["route"] = case["route"]
                if "error" not in result:
                    try:
                        check_dispatch(case, device.read(folder / "trace.json"))
                    except Exception as error:
                        result["error"] = str(error)
                evidence[stage].append(result)
                if "error" in result:
                    evidence["errors"].append(dict(N=c_n, func=c_func, stage=stage,
                                                   error=result["error"],
                                                   returncode=result["returncode"] or 1))
                    if stage == "smoke":
                        raise RuntimeError("Smoke validation failed")
        if matrix.get("callbacks"):
            evidence["callbacks"] = run_callback_checks(cfg, built, mgr.inside(args.cache), out, env, matrix["callbacks"])
        mgr.require(not evidence["errors"], "Validation failed")
        evidence["complete"] = True
    finally:
        mgr.dumps(args.run / cfg["existing_build_validation"]["evidence_record"], evidence)
        print(json.dumps({k: len(evidence[k]) for k in ("smoke", "cases", "callbacks", "errors")}))


if __name__ == "__main__":
    main()