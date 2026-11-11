"""EXP-137 CPU and offline gfx936 checks. Run with python3 -B from the workspace."""
import concurrent.futures
import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/EXP-137"
BUILD = ROOT / "experiments/EXP-136/artifacts/build/EXP-136-packed-tr-head-20261110"
ART = EXP / "artifacts/preflight/odd-inverse-rows-20261111"
SOURCE = ROOT / "rocm-libraries-rocm-7.2.2/projects/rocfft/library/src"
UNITS = ("rtc_stockham_gen.cpp", "rtc_stockham_kernel.cpp", "tree_node_real.cpp")
sys.path.insert(0, str(ROOT))
from tools.workspace_manager import manager as mgr


def run(label, argv):
    command = list(map(str, argv))
    (ART / (label + ".cmd.json")).write_text(json.dumps(command, indent=2) + "\n")
    proc = subprocess.run(command, cwd=ROOT, env=mgr.environment(ART),
                          capture_output=True, text=True, timeout=180)
    (ART / (label + ".out")).write_text(proc.stdout)
    (ART / (label + ".err")).write_text(proc.stderr)
    print(label, proc.returncode, flush=True)
    if proc.returncode:
        raise RuntimeError(f"{label}: {proc.stderr[-4000:]}")
    return proc.stdout


def compile_host(commands, unit, output, source=None):
    entry = next(e for e in commands if e["file"] == str(SOURCE / unit))
    command = entry.get("arguments") or shlex.split(entry["command"])
    command[command.index("-o") + 1] = output
    if source:
        command[command.index("-c") + 1] = source
    run(output.name, command + ["--offload-arch=gfx936", "-mcumode"])


def generate(reuse_host):
    commands = json.loads((BUILD / "compile_commands.json").read_text())
    if not reuse_host:
        for unit in UNITS:
            compile_host(commands, unit, ART / (unit + ".o"))
        compile_host(commands, UNITS[0], ART / "probe.o", EXP / "scripts/probe_generator.cpp")
    for name in [u + ".o" for u in UNITS] + ["probe.o"]:
        assert (ART / name).is_file(), name

    lib = BUILD / "library/src"
    rtc = lib / "CMakeFiles/rocfft-rtc-gen.dir"
    base = rtc / (UNITS[0] + ".o")
    objects = [p for p in rtc.glob("*.o") if p != base]
    objects += list((lib / "CMakeFiles/rocfft-rtc-common.dir").rglob("*.o"))
    objects += list((lib / "device/generator/CMakeFiles/generator.dir").glob("*.o"))
    for name, obj in (("reference", base), ("candidate", ART / base.name)):
        binary = ART / ("generate-" + name)
        directory = ART / name
        directory.mkdir(exist_ok=True)
        run("link-" + name, [mgr.DTK + "/bin/hipcc", "--offload-arch=gfx936", "-mcumode",
                              ART / "probe.o", obj, *sorted(objects),
                              "-pthread", "-ldl", "-lstdc++fs", "-o", binary])
        run("generate-" + name, [binary, directory, name])


def helpers(code):
    begin = code.index("__device__ __forceinline__ double real_xor_sign")
    pack = code.index("void real_pre_pair_odd", begin)
    end = code.index("\n}\n", pack) + len("\n}\n")
    first = code.index("template <typename T> __device__ __forceinline__ T real_inverse_endpoints")
    last = code.index("\n}\n", first) + len("\n}\n")
    return code[first:last] + code[begin:end]


def kernel_body(code):
    return code[code.rindex('extern "C" __global__'):]


def check_odd_output(body, q, columns, lanes, scaled):
    # Stockham renders both store paths. Check the writes in each separately.
    arms = body.split("const unsigned int cc_direct_row = tile_index_in_plane;")[1:]
    assert arms
    registers = q // lanes
    store = re.compile(
        r"store_cb\(real_pointer\(buf_out\),([^,\n]+),R\[(\d+)\]\.([xy])"
        r"(\s*\*\s*scale_factor)?,\s*store_cb_data,\s*nullptr\);"
    )
    for arm in arms:
        writes = store.findall(arm)
        assert len(writes) == 2 * registers
        assert {(int(reg), part) for _, reg, part, _ in writes} == {
            (reg, part) for reg in range(registers) for part in "xy"
        }
        for address, reg, part, scale in writes:
            assert bool(scale) == scaled
            reg = int(reg)
            imaginary = part == "y"
            base = f"cc_direct_row + {columns} + " if imaginary else "cc_direct_row + "
            prefix = f"{base}{2 * columns} * ("
            assert address.startswith(prefix) and address.endswith(")"), address
            index = address[len(prefix):-1]
            offsets = index.split("?")
            wrap = imaginary and reg == registers // 2
            assert (len(offsets) == 2) == wrap
            if wrap:
                assert offsets[0].strip() == f"cc_direct_lane < {(lanes + 1) // 2}"
                offsets = offsets[1].split(":")
            deltas = []
            for expr in offsets:
                expr = expr.strip()
                assert re.fullmatch(r"cc_direct_lane(?:\s*[+-]\s*\d+)*", expr), expr
                deltas.append(sum(int(x.replace(" ", "")) for x in re.findall(r"[+-]\s*\d+", expr)))
            for lane in range(lanes):
                delta = deltas[int(wrap and lane >= (lanes + 1) // 2)]
                actual = 2 * (lane + delta) + imaginary
                expected = (2 * (lane + reg * lanes) + (q if imaginary else 0)) % (2 * q)
                assert actual == expected, (q, reg, part, lane, actual, expected)


def inspect_sources():
    controls = sorted((ART / "reference").glob("*.cpp"))
    assert len(controls) == 12, controls
    for old in controls:
        assert old.read_bytes() == (ART / "candidate" / old.name).read_bytes(), old.name

    samples = []
    for q, columns, lanes in ((625, 256, 125), (1331, 512, 121)):
        for variant in ("baseline", "odd"):
            for suffix in ("", "-callback"):
                path = ART / "candidate" / f"q{q}-{variant}{suffix}.cpp"
                code = path.read_text()
                body = kernel_body(code)
                if variant == "odd":
                    assert "_role11_" in body and "cc_real_twiddles" not in body, path
                    assert "real_pre_pair_odd<" in body and "real_pre_pair<" not in body, path
                    check_odd_output(body, q, columns, lanes, bool(suffix))
                else:
                    assert "_role5_" in body and "cc_real_twiddles" in body, path
                samples.append((q, columns, lanes, variant, bool(suffix), path))
    source = (ART / "candidate/q625-odd.cpp").read_text()
    (ART / "odd_device_helpers.h").write_text(helpers(source))
    run("compile-math", ["c++", "-std=c++17", "-O2", "-I", ART,
                         EXP / "scripts/check_inverse_pack.cpp", "-o", ART / "check-inverse-pack"])
    error = float(run("math", [ART / "check-inverse-pack"]).strip())
    return len(controls), error, samples


def static_isa(sample):
    q, columns, lanes, variant, callbacks, path = sample
    stem = path.stem
    unit = ART / (stem + ".hip.cpp")
    assembly = ART / (stem + ".s")
    unit.write_text("#define ROCFFT_CALLBACKS_ENABLED\n#include <hip/hip_runtime.h>\n"
                    + path.read_text())
    run("device-" + stem, [mgr.DTK + "/bin/hipcc", "-O3", "-std=c++14", "--offload-arch=gfx936",
                            "--cuda-device-only", "-mcumode", "-S", unit, "-o", assembly])
    isa = assembly.read_text()
    metadata = {}
    for key in ("vgpr_count", "sgpr_count", "private_segment_fixed_size", "vgpr_spill_count"):
        match = re.search(r"\." + key + r":\s*(\d+)", isa)
        if match:
            metadata[key] = int(match.group(1))
    counts = dict(
        global_loads=len(re.findall(r"^\s+(?:global|flat|buffer)_load_\w+", isa, re.M)),
        fp64_arithmetic=len(re.findall(r"^\s+v_(?:add|sub|mul|fma|fmac|mac)_f64(?:_\w+)?\b", isa, re.M)),
        vector_xor=len(re.findall(r"^\s+v_xor_b32(?:_\w+)?\b", isa, re.M)),
        barriers=len(re.findall(r"^\s+s_barrier\b", isa, re.M)),
    )
    return dict(N=2 * columns * q, Q=q, WGS=lanes, variant=variant, callbacks=callbacks,
                metadata=metadata, static_instructions=counts,
                generated_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    if sys.argv[1:] not in ([], ["--reuse-host"]):
        raise SystemExit("usage: preflight.py [--reuse-host]")
    ART.mkdir(parents=True, exist_ok=True)
    generate(bool(sys.argv[1:]))
    unchanged, error, samples = inspect_sources()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        isa = list(pool.map(static_isa, samples))
    report = dict(reference="EXP-136", architecture="gfx936", unchanged_sources=unchanged,
                  checked_math_cases=18, max_relative_l2=error, offline_compiles=isa)
    (ART / "preflight.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
