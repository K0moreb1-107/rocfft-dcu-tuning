import os, sys, re, json, shlex, subprocess
from concurrent.futures import ThreadPoolExecutor

preflight_dir = os.path.abspath("experiments/EXP-142/artifacts/preflight/verify")
bdir = os.path.abspath("experiments/EXP-141/artifacts/build/EXP-141-p0-fix-build-20261123")
sdir = os.path.abspath("rocm-libraries-rocm-7.2.2/projects/rocfft/library/src")
hipcc = "/public/software/compiler/dtk-26.04/bin/hipcc"
clang = "/public/software/compiler/dtk-26.04/llvm/bin/clang++"

# 1. Idempotently fix stream_vgpr <= 48u -> max_factor <= 12u in sbrr_streaming_plan.h
plan_h = os.path.join(sdir, "include/sbrr_streaming_plan.h")
with open(plan_h) as f:
    ptxt = f.read()
if "stream_vgpr" in ptxt:
    ptxt = ptxt.replace("    const unsigned int stream_vgpr = max_factor * vpe;\n", "")
    ptxt = ptxt.replace("stream_vgpr <= 48u", "max_factor <= 12u")
    with open(plan_h, "w", newline="\n") as f:
        f.write(ptxt)
    print("Patched sbrr_streaming_plan.h max_factor <= 12u OK", flush=True)
else:
    print("sbrr_streaming_plan.h already patched", flush=True)

def find_obj(name):
    for root_rel in ["library/src/CMakeFiles", "library/src/device/CMakeFiles", "library/src/device/generator/CMakeFiles"]:
        base = os.path.join(bdir, root_rel)
        if not os.path.isdir(base): continue
        for root, _, files in os.walk(base):
            if name in files:
                return os.path.join(root, name)
    raise FileNotFoundError(name)

inc_flags = [
    "-I/public/software/compiler/dtk-26.04/include",
    f"-I{sdir}", f"-I{sdir}/include", f"-I{bdir}/library/src/device",
    f"-I{sdir}/../include", f"-I{bdir}/include/rocfft", f"-I{bdir}/include",
    f"-I{sdir}/device/generator", f"-I{sdir}/device/generator/../../include",
    "-DROCFFT_CC_REAL_FUSION=1", "-DROCFFT_TRTRT_REAL_FUSION=1",
    "-D__HIP_PLATFORM_AMD__=1", "-D__HIP_PLATFORM_HCC__=1", "-D__HIP_ROCclr__=1",
]
verifier_cpp = os.path.join(preflight_dir, "verify_exp142.cpp")
ver_o = os.path.join(preflight_dir, "verify_exp142.o")
rsg_o = os.path.join(preflight_dir, "rtc_stockham_gen_host.o")
ver_bin = os.path.join(preflight_dir, "verify_exp142")

subprocess.check_call([clang, "-O2", "-std=gnu++17", "-Wno-return-type"] + inc_flags + ["-c", verifier_cpp, "-o", ver_o])
link_objs = [
    ver_o, rsg_o,
    find_obj("generator.cpp.o"),
    find_obj("kernel-generator-embed.cpp.o"),
    find_obj("load_store_ops_gen.cpp.o"),
    find_obj("rtc_test_harness.cpp.o"),
    find_obj("compute_scheme.cpp.o"),
    find_obj("rocfft_ostream.cpp.o"),
]
subprocess.check_call([clang, "-O2"] + link_objs + ["-lpthread", "-o", ver_bin])

r = subprocess.run([ver_bin, preflight_dir], capture_output=True, text=True)
print(r.stdout, flush=True)
assert r.returncode == 0, f"verify_exp142 FAILED:\n{r.stderr}"

hip_files = sorted([os.path.join(preflight_dir, f) for f in os.listdir(preflight_dir) if f.startswith("real_") and f.endswith(".hip") and not f.endswith(".inc.hip")])
hiprtc_cpp = os.path.join(preflight_dir, "hiprtc_check.cpp")
hiprtc_bin = os.path.join(preflight_dir, "hiprtc_check")
with open(hiprtc_cpp, "w") as f:
    f.write(r'''
#include <hip/hiprtc.h>
#include <fstream>
#include <iostream>
#include <sstream>
int main(int argc, char** argv) {
    std::ifstream ifs(argv[1]); std::stringstream ss; ss << ifs.rdbuf(); std::string src = ss.str();
    hiprtcProgram prog = nullptr;
    if(hiprtcCreateProgram(&prog, src.c_str(), "rocfft_rtc.hip", 0, nullptr, nullptr) != HIPRTC_SUCCESS) return 2;
    const char* opts[] = {"-O3", "-std=c++14", "--gpu-architecture=gfx936", "-mcumode"};
    if(hiprtcCompileProgram(prog, 4, opts) != HIPRTC_SUCCESS) {
        size_t n = 0; hiprtcGetProgramLogSize(prog, &n); std::string log(n, '\0'); hiprtcGetProgramLog(prog, &log[0]);
        std::cerr << log.substr(0, 1200) << "\n"; hiprtcDestroyProgram(&prog); return 1;
    }
    size_t sz = 0; hiprtcGetCodeSize(prog, &sz); hiprtcDestroyProgram(&prog);
    std::cout << sz << "\n"; return 0;
}
''')
subprocess.check_call([
    clang, "-O2", "-std=gnu++17", "-I/public/software/compiler/dtk-26.04/include",
    "-D__HIP_PLATFORM_AMD__=1", hiprtc_cpp,
    "-L/public/software/compiler/dtk-26.04/lib", "-Wl,-rpath,/public/software/compiler/dtk-26.04/lib",
    "-lhiprtc", "-o", hiprtc_bin
])

def check_real_hip(hip_path):
    tag = os.path.basename(hip_path)[:-4]
    r_rtc = subprocess.run([hiprtc_bin, hip_path], capture_output=True, text=True)
    rtc_ok = (r_rtc.returncode == 0)
    rtc_bytes = int(r_rtc.stdout.strip()) if rtc_ok else -1
    rtc_err = r_rtc.stderr.strip()[:250] if not rtc_ok else ""
    inc_hip = hip_path[:-4] + ".inc.hip"
    s_path = hip_path[:-4] + ".s"
    with open(hip_path) as f:
        src = f.read()
    with open(inc_hip, "w") as f:
        f.write("#include <hip/hip_runtime.h>\n" + src)
    r_asm = subprocess.run([
        hipcc, "-x", "hip", "--cuda-device-only", "-S",
        "-O3", "-std=c++14", "--offload-arch=gfx936", "-mcumode",
        inc_hip, "-o", s_path
    ], capture_output=True, text=True)
    m = {"tag": tag, "rtc_ok": rtc_ok, "rtc_bytes": rtc_bytes, "rtc_err": rtc_err, "asm_ok": r_asm.returncode == 0}
    if r_asm.returncode == 0:
        with open(s_path) as f:
            txt = f.read()
        for k in ["vgpr_count", "sgpr_count", "private_segment_fixed_size", "vgpr_spill_count", "sgpr_spill_count"]:
            mm = re.search(rf"^\s*\.{k}:\s*(\d+)", txt, re.M)
            m[k] = int(mm.group(1)) if mm else -1
        m["barriers"] = len(re.findall(r"^\s*s_barrier\b", txt, re.M))
    else:
        m["asm_err"] = " | ".join([l for l in r_asm.stderr.splitlines() if "error:" in l][:2])
    return m

print(f"\n=== 4. Dual-Compiling {len(hip_files)} Real Production RTC Kernels ===", flush=True)
with ThreadPoolExecutor(max_workers=8) as ex:
    real_res = list(ex.map(check_real_hip, hip_files))

print(f"{'tag':<30} {'hipRTC':>7} {'codeB':>6} {'vgpr':>4} {'sgpr':>4} {'privB':>5} {'spSt':>4} {'bar':>3}", flush=True)
print("-" * 72, flush=True)
all_pass = True
for r in real_res:
    if r["rtc_ok"] and r["asm_ok"]:
        print(f"{r['tag']:<30} {'PASS':>7} {r['rtc_bytes']:6d} {r['vgpr_count']:4d} {r['sgpr_count']:4d} {r['private_segment_fixed_size']:5d} {r['vgpr_spill_count']:4d} {r['barriers']:3d}", flush=True)
        if r["private_segment_fixed_size"] != 0 and "_cb" not in r["tag"]:
            all_pass = False
    else:
        all_pass = False
        print(f"{r['tag']:<30} FAIL rtc={r['rtc_ok']} asm={r['asm_ok']} {r.get('rtc_err','')} {r.get('asm_err','')}", flush=True)

for sample in ["real_595_dp_fwd_op.hip", "real_595_dp_back_op_planar.hip"]:
    with open(os.path.join(preflight_dir, sample)) as f:
        txt = f.read()
    pos = txt.find('extern "C"')
    print(f"\n=== Preview {sample} ===", flush=True)
    print("\n".join(txt[pos:].splitlines()[:35]), flush=True)

with open(os.path.join(bdir, "compile_commands.json")) as f:
    ccdb = json.load(f)
def recheck_tu(fn):
    entry = [e for e in ccdb if e["file"].endswith("/" + fn)][0]
    tokens = shlex.split(entry["command"])
    for i, t in enumerate(tokens):
        if t == "-o" and i + 1 < len(tokens):
            tokens[i + 1] = os.path.join(preflight_dir, fn + ".o")
    r = subprocess.run(tokens, cwd=entry["directory"], capture_output=True, text=True)
    return (fn, r.returncode, [l for l in r.stderr.splitlines() if "error:" in l][:5])

with ThreadPoolExecutor(max_workers=3) as ex:
    for fn, rc, errs in ex.map(recheck_tu, ["rtc_stockham_kernel.cpp", "tree_node_1D.cpp", "tree_node.cpp"]):
        print(f"Re-check {fn}: rc={rc} errs={len(errs)}", flush=True)
        assert rc == 0, f"{fn} failed: {errs}"

assert all_pass, "One or more real RTC kernel checks failed or spilled!"
print("ALL PRODUCTION PREFLIGHT CHECKS PASSED 100%!", flush=True)
