"""Validate the output row mapping and the actual final dispatch of the complex FFT."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import validate_recursive as recursive

device = recursive.device


def check_dispatch(case, trace):
    if case["route"] not in ("unmodified", "outer_store"):
        recursive.check_dispatch(case, trace)
    names = [event["name"] for event in sorted(trace["traceEvents"], key=lambda event: event.get("ts", 0))
             if event.get("cat") == "HIPOPS" and event["name"].startswith(("fft_rtc_", "transpose_rtc_"))]
    require = device.mgr.require
    marked = [name for name in names if "_packed_rt" in name]
    if not case.get("tile_rows"):
        require(names and not marked, "Unexpected packed terminal store on control")
        if case.get("outer"):
            count, remainder = divmod(len(names), 3)
            require(count >= 2 and remainder == 0, "Incomplete fallback trace")
            for i, direction in enumerate(("fwd", "fwd", "back")):
                row, last = names[(i+1)*count-2:(i+1)*count]
                require(row.startswith(f"fft_rtc_{direction}_len_{case['outer']}_")
                        and last.startswith("transpose_rtc_"), "Fallback lost its terminal transpose")
        return

    # The numerical helper executes forward twice, then inverse once.
    count, remainder = divmod(len(names), 3)
    require(count > 0 and remainder == 0 and names[:count] == names[count:2*count],
            "Unexpected complex transform sequence")
    require(len(marked) == 3, "Expected one packed store per complex transform")
    for i, direction in enumerate(("fwd", "fwd", "back")):
        last = names[(i+1)*count-1]
        require(last.startswith(f"fft_rtc_{direction}_len_{case['outer']}_") and "_packed_rt" in last,
                f"Final dispatch differs: {last}")
        m = re.search(r"_wgs_([0-9]+)_tpt_([0-9]+)_", last)
        require(m and int(m[1]) == case["tile_rows"] * int(m[2]), "Wrong terminal tile width")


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
    device.checked(spec["recursive_validator"])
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
