"""Compare dispatch and per-kernel counters of the stable and EXP-145 libraries."""
import argparse
import collections
import json
import math
import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/EXP-128/scripts"),
                str(ROOT / "experiments/EXP-129/scripts")]
from tools.workspace_manager import manager as mgr
from cc_regression_evidence import pmc_blocks

MODES = {"trace": [], "general": ["--pmc"], "read": ["--pmc-read"], "write": ["--pmc-write"]}
REQUIRED = {"general": {"vgpr count", "sgpr count", "scratch size", "shared memory size"},
            "read": {"number of L2 cache read requests", "size of L2 cache read"},
            "write": {"number of L2 cache write requests", "size of L2 cache write"}}


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def checked(spec):
    path = mgr.inside(spec["path"])
    mgr.require(mgr.common.sha(path) == spec["sha256"], "Diagnostic input differs: " + str(path))
    return path


def transform(name):
    return name.startswith(("fft_rtc_", "transpose_rtc_", "real_", "r2c_copy", "herm2c_copy",
                            "c2r_copy", "c2herm_copy"))


def observe(binary, item, mode, env, folder):
    folder.mkdir(parents=True)
    (folder / "prof-data").mkdir()
    settings = dict(env, TMPDIR=str(folder))
    cmd = [mgr.DTK + "/bin/hipprof", "--hip-trace", "--trace-args", "--output-type", "0"]
    if mode == "trace":
        settings.update(ROCFFT_LAYER="8", ROCFFT_LOG_PLAN_PATH=str(folder / "plan.txt"))
    else:
        cmd.extend(MODES[mode] + ["--pmc-type", "0"])
    cmd.extend(["-o", str(folder / "capture"), "-d", str(folder / "prof-data"),
                str(binary), str(item["N"]), item["func"]])
    with (folder / "process.log").open("x") as log:
        proc = subprocess.run(cmd, cwd=folder, env=settings, stdout=log, stderr=subprocess.STDOUT, timeout=360)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    lines = [line.split("EXP142_CHECK ", 1)[1] for line in (folder / "process.log").read_text(
        errors="replace").splitlines() if line.startswith("EXP142_CHECK ")]
    mgr.require(len(lines) == 1, "Missing numerical result from validation helper")
    numerical = json.loads(lines[0])
    errors = [numerical["err_a"]]
    if item["func"] == "z2z_1d":
        errors.append(numerical["err_b"])
    mgr.require(all(math.isfinite(x) and 0 <= x < 1e-9 for x in errors), "Numerical validation failed")
    if mode == "trace":
        events = json.loads((folder / "capture.json").read_text())["traceEvents"]
        kernels = [dict(name=x["name"], duration_us=x["dur"], ts_us=x["ts"])
                   for x in events if x.get("cat") == "HIPOPS" and transform(x.get("name", ""))]
        kernels.sort(key=lambda x: x["ts_us"])
    else:
        kernels = [b for b in pmc_blocks((folder / "capture.txt").read_text(errors="replace"))
                   if transform(b["name"])]
        mgr.require(all(REQUIRED[mode] <= set(b["fields"]) for b in kernels),
                    "Missing per-kernel counters in " + mode)
    mgr.require(kernels, "No FFT dispatch records for " + mode)
    return dict(numerical=numerical, kernels=kernels)


def execute(cfg, run, cache):
    spec = cfg["layout_profile"]
    binary, identity = (checked(spec[key]) for key in ("binary", "identity"))
    prereg = json.loads(checked(spec["paired_preregistration"]).read_text())
    env = mgr.environment(cache)
    gpu = json.loads(subprocess.check_output([str(identity)], env=env, text=True))
    mgr.require(gpu["count"] == 1 and gpu["arch"].split(":")[0] == cfg["gpu_arch"],
                "Expected one gfx936 device")
    arms = {}
    for arm in ("previous", "candidate"):
        current = cfg["arms"][arm]
        ref = prereg["arms"][arm]
        lib = mgr.inside(Path(current["install"]) / "lib/librocfft.so.0.1")
        mgr.require(current["install"] == ref["install"] and
                    mgr.common.sha(lib) == current["library_sha256"] == ref["library_sha256"],
                    "Library differs from the paired timing run: " + arm)
        selected = dict(env, LD_PRELOAD=str(lib), LD_LIBRARY_PATH=str(lib.parent) + ":" + env["LD_LIBRARY_PATH"])
        linked = subprocess.check_output(["ldd", str(binary)], env=selected, text=True)
        (run / ("ldd-" + arm + ".txt")).write_text(linked)
        libs = {Path(line.split("=>")[-1].split()[0]).resolve() for line in linked.splitlines()
                if "librocfft.so" in line}
        mgr.require(libs == {lib} and "not found" not in linked, "Wrong rocFFT linkage for " + arm)
        arms[arm] = selected
    report = dict(job_id=os.environ["SLURM_JOB_ID"], node=socket.gethostname(), gpu=gpu,
                  allocation=mgr.common.single_gpu_allocation(os.environ), complete=False, formal=False,
                  cases=cfg["cases"], libraries={a: cfg["arms"][a]["library_sha256"] for a in arms},
                  captures=[], errors=[])
    destination = run / "layout-profile.json"
    write(destination, report)
    for i, item in enumerate(cfg["cases"]):
        traces = {}
        for j, mode in enumerate(MODES):
            for arm in (("candidate", "previous") if (i + j) % 2 == 0 else ("previous", "candidate")):
                folder = run / f"{item['N']}-{item['func']}" / arm / mode
                entry = dict(N=item["N"], func=item["func"], arm=arm, mode=mode,
                             directory=str(folder.relative_to(run)))
                try:
                    result = observe(binary, item, mode, arms[arm], folder)
                    names = collections.Counter(k["name"] for k in result["kernels"])
                    if mode == "trace":
                        traces[arm] = names
                    else:
                        mgr.require(set(names) == set(traces.get(arm, {})),
                                    "Profile kernel names differ from the trace")
                    write(folder / "kernels.json", result)
                    report["captures"].append(dict(entry, dispatch_records=sum(names.values())))
                except Exception as error:
                    report["errors"].append(dict(entry, error=str(error),
                                                 returncode=getattr(error, "returncode", None) or 1))
                write(destination, report)
    mgr.require(json.loads(subprocess.check_output([str(identity)], env=env, text=True)) == gpu,
                "Diagnostic GPU changed")
    report["complete"] = not report["errors"]
    write(destination, report)
    mgr.require(report["complete"], "See per-case errors in layout-profile.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "run", "build", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    execute(mgr.load(args.config), mgr.inside(args.run), mgr.inside(args.cache))
