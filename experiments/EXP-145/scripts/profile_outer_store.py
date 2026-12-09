"""Verify the timing arms, then compare their terminal FFT stages on the same GPU."""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profile_layout as profile
from tools.workspace_manager import revalidate

mgr = profile.mgr


def bind_pair(cfg, run):
    spec = cfg["layout_profile"]
    timing_path = profile.checked(cfg["diagnostic_timing"])
    timing = mgr.load(timing_path)
    pair = timing["paired_v4"]
    prior = pair["prior_validation"]
    mgr.require(cfg["resources"]["dependency"] == "afterok:" + pair["validation_job_id"],
                "Counter run requires the candidate validation")
    arms, acceptance = {}, {}
    for arm, ref in (("previous", prior), ("candidate", pair)):
        val = revalidate.prerequisite(timing, dict(validation_config=str(profile.checked(ref["validation"])),
                                                   validation_job_id=ref["validation_job_id"]))
        acceptance[arm] = revalidate.verify_acceptance(val["paths"], val["built"], val["command"],
                                                       val["filename"], val["job_id"])
        arms[arm] = val["built"]["arm"]
        mgr.require(all(cfg["arms"][arm][key] == arms[arm][key] for key in ("install", "library_sha256")),
                    "Diagnostic library differs from the accepted timing library: " + arm)
    path = run / "validated-pair.json"
    profile.write(path, dict(arms=arms, acceptance=acceptance, timing_manifest=cfg["diagnostic_timing"]))
    spec["paired_preregistration"] = dict(path=str(path), sha256=mgr.common.sha(path))


def counter(kernel, name, unit=""):
    raw = kernel["fields"][name]
    match = re.fullmatch(r"([0-9.eE+-]+)" + re.escape(unit), raw)
    mgr.require(match, "Unexpected units for " + name + ": " + raw)
    return float(match[1])


def terminal_stages(cfg, run):
    entries = []
    cases = cfg["layout_profile"]["cases"]
    mgr.require([(c["N"], c["func"]) for c in cases] == [(c["N"], c["func"]) for c in cfg["cases"]],
                "Registered counter geometries differ from the case list")
    for case in cases:
        for arm in ("previous", "candidate"):
            folder = run / f"{case['N']}-{case['func']}" / arm
            kernels = {mode: json.loads((folder / mode / "kernels.json").read_text())["kernels"]
                       for mode in profile.MODES}
            trace = kernels["trace"]
            names = [k["name"] for k in trace]
            for mode in ("read", "write", "general"):
                kernels[mode].sort(key=lambda k: int(k["fields"]["kernel dispatch index"]))
                mgr.require([k["name"] for k in kernels[mode]] == names, "Counter dispatch order differs")
            count, rem = divmod(len(trace), 3)
            mgr.require(not rem and count >= 2 and names[:count] == names[count:2*count],
                        "Invalid forward/forward/inverse dispatch sequence")
            for i, direction in enumerate(("fwd", "fwd", "back")):
                end = (i + 1) * count
                packed = "_packed_rt" in names[end-1]
                idx = [end-1] if packed else [end-2, end-1]
                mgr.require(names[idx[0]].startswith(f"fft_rtc_{direction}_len_{case['outer']}_")
                            and (packed or names[end-1].startswith("transpose_rtc_")),
                            "Unexpected terminal FFT or transpose")
                mgr.require(packed == (arm == "candidate" and bool(case["tile_rows"])),
                            "Terminal layout differs from preregistered geometry")
                out = dict(N=case["N"], arm=arm, direction=direction, execution=i+1, packed=packed,
                           kernels=[names[k] for k in idx], duration_us=sum(trace[k]["duration_us"] for k in idx),
                           scratch_by_kernel=[counter(kernels["general"][k], "scratch size") for k in idx],
                           vgpr_by_kernel=[counter(kernels["general"][k], "vgpr count") for k in idx])
                for mode in ("read", "write"):
                    bytes_ = sum(counter(kernels[mode][k], "size of L2 cache " + mode, "(kilobytes)")
                                 for k in idx) * 1024
                    requests = sum(counter(kernels[mode][k], "number of L2 cache " + mode + " requests")
                                   for k in idx)
                    out["l2_" + mode + "_bytes_per_element"] = bytes_ / case["N"]
                    out["l2_" + mode + "_requests_per_element"] = requests / case["N"]
                entries.append(out)
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "run", "build", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    cfg, run = mgr.load(args.config), mgr.inside(args.run)
    bind_pair(cfg, run)
    profile.execute(cfg, run, mgr.inside(args.cache))
    profile.write(run / "outer-stages.json", dict(formal=False, stages=terminal_stages(cfg, run)))
