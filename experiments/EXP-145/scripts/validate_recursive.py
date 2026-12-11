"""Check numerical results and actual gfx936 dispatch for both EXP-145 paths."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


EXPERIMENTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENTS / "EXP-144" / "scripts"))
import validate_device as device


def has_kernel(names, direction, length, suffix):
    prefix = f"fft_rtc_{direction}_len_{length}_"
    return any(name.startswith(prefix) and suffix in name for name in names)


def check_dispatch(case, trace):
    names = [event["name"] for event in sorted(trace["traceEvents"], key=lambda e: e.get("ts", 0))
             if event.get("cat") == "HIPOPS"]
    route = case["route"]
    require = device.mgr.require
    if route in ("odd_recursive", "odd_direct"):
        direction = "fwd" if case["func"] == "d2z_1d" else "back"
        require(not any(name.startswith(("r2c_copy", "herm2c_copy", "c2r_copy", "c2herm_copy"))
                        for name in names), "Unexpected full-length real/complex copy")
        kernels = [n for n in names if n.startswith(("fft_rtc_", "transpose_rtc_"))]
        starts = [i for i, n in enumerate(kernels) if "_trtrt_real_odd_v1_role12_" in n]
        require(starts and starts[0] == 0, "Missing compact odd input kernel")
        for pos, start in enumerate(starts):
            end = starts[pos + 1] if pos + 1 < len(starts) else len(kernels)
            seq = kernels[start:end]
            require(len(seq) >= 4 and "_trtrt_real_odd_v1_role13_" in seq[1]
                    and "_trtrt_real_odd_v1_role14_" in seq[-1], "Wrong compact stage order")
            if route == "odd_direct":
                require(len(seq) == 4, "Direct odd control changed")
            else:
                require(has_kernel(seq[:1], direction, case["first"], "_role12_"),
                        "Wrong direct axis for Hermitian input")
                for length in case["inner"]:
                    require(has_kernel(seq[2:-1], direction, length, "_sbrr"),
                            f"Missing interior row length {length}")
    else:
        for direction in ("fwd", "back"):
            if route == "complex_direct":
                for length in case["inner"]:
                    require(has_kernel(names, direction, length, "_sbrr"), "Direct control changed")
                require(not any("_sbcc" in n or "_sbrc" in n for n in names),
                        "Unexpected block kernel on direct control")
                continue
            require(route in ("block_cc", "block_crt"), f"Unknown route {route}")
            require(has_kernel([n for n in names if "_sbcc" in n],
                               direction, case["col"], "_twd"),
                    "Missing column FFT with the inner twiddle")
            suffix = "_sbrc" if route == "block_cc" else "_sbrr"
            require(has_kernel(names, direction, case["row"], suffix), "Wrong second block stage")
            require(has_kernel(names, direction, case["outer"], "_sbrr"), "Wrong outer FFT")
        if route != "complex_direct":
            require(not any(n.startswith("transpose_rtc_") and "_dim3_" in n and "_twd" in n
                            for n in names), "Standalone inner twiddle transpose still dispatched")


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
                    smoke=[], cases=[], errors=[])
    try:
        binary = device.compile_helper(cfg, built, mgr.inside(args.cache), env, out / "compile.log")
        for stage in ("smoke", "cases"):
            for case in matrix[stage]:
                folder = out / f"{stage}-{case['N']}-{case['func']}"
                result = device.run_case(binary, case, "candidate", folder, env, cc_dispatch)
                result["route"] = case["route"]
                if "error" not in result:
                    try:
                        check_dispatch(case, device.read(folder / "trace.json"))
                    except Exception as error:
                        result["error"] = str(error)
                evidence[stage].append(result)
                if "error" in result:
                    evidence["errors"].append(dict(N=case["N"], func=case["func"], stage=stage,
                                                   error=result["error"],
                                                   returncode=result["returncode"] or 1))
                    if stage == "smoke":
                        raise RuntimeError("Smoke validation failed")
        mgr.require(not evidence["errors"], "Validation failed")
        evidence["complete"] = True
    finally:
        mgr.dumps(args.run / cfg["existing_build_validation"]["evidence_record"], evidence)
        print(json.dumps({k: len(evidence[k]) for k in ("smoke", "cases", "errors")}))


if __name__ == "__main__":
    main()
