"""Validate EXP-137 numerical accuracy and the two actual CC launches."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/fft_measurement"),
                str(ROOT / "experiments/EXP-129/scripts")]
from cc_dispatch import inspect_dispatch
from gate_validation_support import CaseError, read_numerical_outputs, run, write
from tools.workspace_manager import manager as mgr
from tools.workspace_manager.validation_finish import finish

PROFILE = "exp137-odd-inverse-cc-numerical-path"
EVIDENCE = "odd-inverse-cc-validation.json"


def check_path(case, names, sources):
    n, c, q = (case[key] for key in ("N", "C", "Q"))
    roles = case["roles"]
    mgr.require(len(names) == 2 and "_sbcc" in names[0] and "_sbrc" in names[1],
                f"expected two CC launches, got {names}")
    digests = {}
    for role, name in zip(roles, names):
        marker = f"_cc_local_v6_role{role}_C{c}_Q{q}_"
        mgr.require(marker in name and f"_N{n}_" in name,
                    f"expected role {role} at {c} x {q}, got {name}")
        bodies = set(sources.get(name, []))
        mgr.require(len(bodies) == 1, f"expected unique RTC source for {name}")
        source = next(iter(bodies))
        digests[name] = hashlib.sha256(source.encode()).hexdigest()
        if role not in (5, 7, 11):
            continue
        body = source[source.rindex('extern "C" __global__'):]
        if role == 11:
            mgr.require("cc_real_twiddles" not in body and "real_pre_pair_odd<" in body
                        and "cc_direct_row" in body and name.endswith("_lds"),
                        "new inverse row preprocessing or direct output is missing")
        else:
            mgr.require("cc_real_twiddles" in body and "real_pre_pair_odd<" not in body,
                        "control selected the odd inverse packing")
    return digests


def trace_case(binary, case, env, folder):
    n, func = case["N"], case["func"]
    profile, metadata = folder / "profile", folder / "metadata"
    harness = profile / "harness"
    for path in (harness, profile / "data", metadata):
        path.mkdir(parents=True)
    selected = dict(env, FFT_TEST_OUT=str(harness), ROCFFT_LAYER="40",
                    ROCFFT_LOG_PLAN_PATH=str(metadata / "plan.txt"),
                    ROCFFT_LOG_RTC_PATH=str(metadata / "rtc.txt"))
    run([mgr.DTK + "/bin/hipprof", "--hip-trace", "--trace-args", "--output-type", "0",
         "-o", profile / "trace", "-d", profile / "data", binary, n, 1, func],
        selected, profile, "trace")
    child = re.search(r"exited with status:\s*(\d+)", (profile / "trace.err").read_text())
    numerical = read_numerical_outputs(harness, n, func, int(child[1]) if child else None)
    try:
        events = json.loads((profile / "trace.json").read_text())["traceEvents"]
        launches, correlation = inspect_dispatch((metadata / "plan.txt").read_text(), events, func)
        names = [launch["name"] for launch in launches]
        sources = {}
        for name, body in re.findall(r"^// ROCFFT_RTC_BEGIN (\S+)\n(.*?)^// ROCFFT_RTC_END \1\s*$",
                                     (metadata / "rtc.txt").read_text(), re.M | re.S):
            sources.setdefault(name, []).append(body)
        digests = check_path(case, names, sources)
    except (ValueError, KeyError, OSError) as error:
        raise CaseError("actual CC dispatch", str(error)) from error
    return dict(N=n, func=func, check=numerical), dict(
        N=n, func=func, C=case["C"], Q=case["Q"], actual_names=names,
        correlation=correlation, source_sha256=digests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "build-record", "run", "build", "cache"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    config = mgr.load(args.config)
    settings = config["validation"]
    mgr.require(settings["profile"] == PROFILE, "wrong validation profile")
    mgr.require(mgr.common.sha(Path(__file__)) == config["post_build_validation"]["sha256"],
                "validator differs from submitted source")
    matrix_file = mgr.inside(settings["matrix"])
    manifest = mgr.inside(settings["dependency_manifest"])
    mgr.require(mgr.common.sha(matrix_file) == settings["matrix_sha256"], "matrix differs")
    mgr.require(mgr.common.sha(manifest) == settings["dependency_manifest_sha256"],
                "validation dependency manifest differs")
    dependencies = json.loads(manifest.read_text())["dependencies"]
    for dependency in dependencies:
        mgr.require(mgr.common.sha(mgr.inside(dependency["path"])) == dependency["sha256"],
                    "validation dependency differs: " + dependency["path"])

    matrix = json.loads(matrix_file.read_text())
    cases, smoke_count = matrix["cases"], matrix["smoke_count"]
    mgr.require(len({(case["N"], case["func"]) for case in cases}) == len(cases) == settings["case_count"]
                and smoke_count == 2 and all(case["roles"] == [4, 11] for case in cases[:smoke_count]),
                "invalid validation cases")
    built = json.loads(args.build_record.read_text())
    mgr.require(built["complete"] and built["experiment"] == config["experiment"] == "EXP-137"
                and built["job_id"] == settings["build_job_id"], "wrong candidate build")
    arm = built["arm"]
    install = mgr.inside(arm["install"])
    library = install / "lib/librocfft.so.0.1"
    mgr.require(mgr.common.sha(library) == arm["library_sha256"], "candidate library differs")
    binary, identity = (mgr.inside(settings[key]) for key in ("binary", "identity_binary"))
    for key, path in (("binary", binary), ("identity_binary", identity)):
        mgr.require(mgr.common.sha(path) == settings[key + "_sha256"], "helper differs: " + key)

    env = mgr.environment(args.cache)
    env.update(LD_PRELOAD=str(library), LD_LIBRARY_PATH=str(install / "lib") + ":" + env["LD_LIBRARY_PATH"],
               FFT_TEST_ITERS="30")
    gpu = json.loads(subprocess.check_output([str(identity)], env=env, text=True))
    mgr.require(gpu["count"] == 1 and gpu["arch"].split(":")[0] == "gfx936"
                and re.fullmatch(r"[0-9a-f]{32}", gpu["uuid"]) and int(gpu["uuid"], 16),
                "single gfx936 required")
    folder = args.run / "odd-inverse-cc-validation"
    folder.mkdir()
    loaded = subprocess.check_output(["ldd", str(binary)], env=env, text=True)
    (folder / "ldd.txt").write_text(loaded)
    libraries = {Path(line.split("=>")[-1].split()[0]).resolve()
                 for line in loaded.splitlines() if "librocfft.so" in line}
    mgr.require("not found" not in loaded and libraries == {library.resolve()}, "wrong loaded rocFFT")

    started = time.monotonic()
    record = dict(complete=False, formal=False, profile=PROFILE, gpu=gpu,
                  source_commit=arm["source_commit"], library_sha256=arm["library_sha256"],
                  matrix_sha256=settings["matrix_sha256"], numerical=[], dispatch=[], failures=[])

    def save():
        record["elapsed_seconds"] = time.monotonic() - started
        write(args.run / EVIDENCE, record)

    try:
        for index, case in enumerate(cases):
            n, func = case["N"], case["func"]
            try:
                numerical, dispatch = trace_case(binary, case, env, folder / f"{n}-{func}")
                record["numerical"].append(numerical)
                record["dispatch"].append(dispatch)
                print("ODD_CC_PASS", n, func, flush=True)
            except Exception as error:
                record["failures"].append(dict(N=n, func=func, stage=getattr(error, "stage", "case"),
                    error=type(error).__name__, message=str(error),
                    returncode=getattr(error, "returncode", None) or 1))
                print("ODD_CC_FAIL", n, func, error, flush=True)
                if index < smoke_count:
                    raise RuntimeError("representative odd CC validation failed") from error
            save()
        mgr.require(not record["failures"] and len(record["dispatch"]) == len(record["numerical"]) == len(cases),
                    "independent validation failures: " + str(record["failures"]))
        finish(record, built, gpu, env, library, identity)
    except Exception as error:
        record["failure"] = dict(error=type(error).__name__, message=str(error))
        raise
    finally:
        save()
    print(json.dumps(dict(complete=True, cases=len(cases), elapsed_seconds=record["elapsed_seconds"])))


if __name__ == "__main__":
    main()
