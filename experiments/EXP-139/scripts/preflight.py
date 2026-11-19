"""Build the changed translation units and compile real CC kernels from the existing function pool."""
import concurrent.futures
import hashlib
import json
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.workspace_manager import manager

EXP = ROOT / "experiments/EXP-139"
ART = EXP / "artifacts/preflight/cc-precision"
BUILD = ROOT / "experiments/EXP-138/artifacts/build/EXP-138-odd-row-paired-build-20261118"
PROJECT = ROOT / "rocm-libraries-rocm-7.2.2/projects/rocfft"
LIB = BUILD / "library/src"


def run(label, args):
    args = list(map(str, args))
    (ART / (label + ".cmd.json")).write_text(json.dumps(args, indent=2) + "\n")
    with (ART / (label + ".log")).open("w") as log:
        result = subprocess.run(args, cwd=ROOT, env=manager.environment(ART),
                                stdout=log, stderr=subprocess.STDOUT, timeout=300)
    if result.returncode:
        raise RuntimeError(label + ": " + (ART / (label + ".log")).read_text()[-3500:])


def check_boundary_math():
    header = (PROJECT / "library/src/device/generator/real_transform_common.h").read_text()
    start = header.index("template <typename T> __device__ __forceinline__ void real_post_pair")
    value_helpers = header[start:header.index(')src";', start)]
    start = header.index("template <typename T>", header.index("inline std::string real_odd_inverse_device_helpers"))
    (ART / "cc_value_helpers.h").write_text(value_helpers + header[start:header.index(')src";', start)])
    # Use the host GCC toolset for native _Float16 arithmetic and conversion to the reference type.
    run("compile-math", ["/opt/rh/gcc-toolset-12/root/usr/bin/g++", "-std=c++17", "-O2", "-march=native",
                         "-ffp-contract=off", "-I", ART,
                         EXP / "scripts/check_boundary_math.cpp", "-o", ART / "check-boundary-math"])
    run("check-math", [ART / "check-boundary-math"])
    return (ART / "check-math.log").read_text().splitlines()


def main():
    ART.mkdir(parents=True, exist_ok=True)
    generated = ART / "generated"
    generated.mkdir(exist_ok=True)
    arithmetic = check_boundary_math()
    commands = json.loads((BUILD / "compile_commands.json").read_bytes())

    def compile_host(item):
        unit, output, source = item
        cfg = next(e for e in commands if e["file"] == str(PROJECT / "library/src" / unit))
        args = cfg.get("arguments") or shlex.split(cfg["command"])
        args[args.index("-o") + 1] = ART / (output + ".o")
        args[args.index("-c") + 1] = source or PROJECT / "library/src" / unit
        run(output, args + ["-I" + str(PROJECT / "shared"), "-mcumode"])

    units = ("tree_node_real.cpp", "tree_node_1D.cpp", "rtc_stockham_gen.cpp", "rtc_transpose_gen.cpp")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as workers:
        list(workers.map(compile_host, [(u, u, None) for u in units] +
                         [("rtc_stockham_gen.cpp", "probe", EXP / "scripts/probe_cc_precision.cpp")]))
    rtc = LIB / "CMakeFiles/rocfft-rtc-gen.dir"
    objects = [f for f in sorted(rtc.glob("*.o"))
               if f.name not in ("rtc_stockham_gen.cpp.o", "rtc_transpose_gen.cpp.o")]
    objects += sorted((LIB / "CMakeFiles/rocfft-rtc-common.dir").rglob("*.o"))
    objects += sorted((LIB / "device/generator/CMakeFiles/generator.dir").glob("*.o"))
    objects += sorted((LIB / "device/CMakeFiles/rocfft-function-pool.dir").glob("*.o"))
    hipcc = manager.DTK + "/bin/hipcc"
    run("link", [hipcc, "--offload-arch=gfx936", "-mcumode", ART / "probe.o",
                 ART / "rtc_stockham_gen.cpp.o", ART / "rtc_transpose_gen.cpp.o", *objects,
                 "-pthread", "-ldl", "-lstdc++fs", "-o", ART / "probe"])
    run("generate", [ART / "probe", generated])
    files = sorted(generated.glob("*.cpp"))
    if len(files) != 144:
        raise RuntimeError(f"expected 144 generated kernels, found {len(files)}")

    def device(path):
        output = ART / (path.stem + ".s")
        run(path.stem, [hipcc, "-O3", "-std=c++17", "--offload-arch=gfx936",
                        "--cuda-device-only", "-mcumode", "-DROCFFT_CALLBACKS_ENABLED", "-x", "hip", "-S", path, "-o", output])
        return {"case": path.stem, "assembly_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}

    checks, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as workers:
        tasks = {workers.submit(device, f): f for f in files}
        for future in concurrent.futures.as_completed(tasks):
            try:
                checks.append(future.result())
            except Exception as err:
                errors.append(str(err))
    report = {"host_units": list(units), "typed_arithmetic": arithmetic, "compiled": dict(Counter(c["case"].split("-")[0] for c in checks)),
              "checks": sorted(checks, key=lambda c: c["case"]), "errors": errors}
    (ART / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["compiled"], "failures", len(errors), flush=True)
    if errors:
        raise RuntimeError(errors[0])


if __name__ == "__main__":
    main()
