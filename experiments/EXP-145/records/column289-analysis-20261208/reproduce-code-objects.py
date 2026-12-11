"""Generate selected SBCC code objects with the measured EXP-145 host tools, without a GPU."""
from pathlib import Path
import hashlib
import json
import os
import shlex
import struct
import subprocess
import sys
import tempfile

root = Path.cwd()
assert str(root) == "/public/home/zhangkewei/zr"
exp = root / "experiments/EXP-145"
build = next((exp / "artifacts/build").glob("EXP-145-recursive-layout-v1-build-*"))
library = build / "library/src"
rtc = library / "rocfft_rtc_helper"
factory = root / "rocm-libraries-rocm-7.2.2/projects/rocfft/library/src"
record = exp / "records/column289-analysis-20261208/offline-resources.json"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def elf_note(code):
    magic = b"\x7fELF\x02\x01"
    if code[:6] != magic:
        pos = code.find(magic)
        if pos < 0:
            raise ValueError(f"Unknown code-object container: {code[:64]!r}, {len(code)} bytes")
        code = code[pos:]
    header = struct.unpack_from("<HHIQQQIHHHHHH", code, 16)
    shoff, entry_size, count = header[5], header[10], header[11]
    for index in range(count):
        section = struct.unpack_from("<IIQQQQIIQQ", code, shoff + index * entry_size)
        if section[1] != 7:
            continue
        offset, end = section[4], section[4] + section[5]
        while offset + 12 <= end:
            namesz, descsz, kind = struct.unpack_from("<III", code, offset)
            name = code[offset + 12:offset + 12 + namesz].rstrip(b"\x00")
            desc = offset + 12 + (namesz + 3) // 4 * 4
            if kind == 32 and b"amdhsa.kernels" in code[desc:desc+descsz]:
                return code[desc:desc+descsz]
            offset = desc + (descsz + 3) // 4 * 4
    raise ValueError("No AMDHSA metadata note")

cpp = r"""
int main(int argc, char** argv)
{
    if(argc != 6)
        return 2;
    const auto base = std::stoul(argv[1]);
    const int direction = std::stoi(argv[2]);
    const bool inplace = std::stoi(argv[3]);
    const auto length = std::stoul(argv[4]);
    const unsigned bwd = std::stoul(argv[5]);
    const unsigned tpt = length == 52 ? 13 : (length == 121 ? 11 : 17);
    const auto precision = rocfft_precision_double;
    const auto placement = inplace ? rocfft_placement_inplace : rocfft_placement_notinplace;
    const auto scheme = CS_KERNEL_STOCKHAM_BLOCK_CC;
    const auto type = rocfft_array_type_complex_interleaved;
    const auto direct = DirectRegType::TRY_ENABLE_IF_SUPPORT;
    const auto intr = IntrinsicAccessType::DISABLE_BOTH;
    const auto cb = CallbackType::NONE;
    const auto blue = BluesteinFuseType::BFT_NONE;
    const auto pp = PartialPassType::PPT_NONE;
    const auto pp_params = StockhamPartialPassParams();
    std::vector<unsigned> factors = length == 52 ? std::vector<unsigned>{13,4}
                                  : length == 121 ? std::vector<unsigned>{11,11} : std::vector<unsigned>{17,17};
    StockhamGeneratorSpecs specs(factors, {}, {static_cast<unsigned>(precision)},
                                 bwd * tpt, PrintScheme(scheme));
    specs.threads_per_transform = tpt;
    specs.half_lds = false;
    specs.direct_to_from_reg = true;
    specs.ebtype = EmbeddedType::NONE;
    specs.static_dim = length == 52 ? 0 : 2;
    specs.wgs_is_derived = true;
    const auto name = stockham_rtc_kernel_name(specs, specs, scheme, direction, precision, placement,
                        type, type, false, base, 3, false, direct, intr, NONE, cb, blue, pp, pp_params, {}, {});
    std::cerr << name << "\n";
    std::cout << stockham_rtc(specs, specs, pp_params, nullptr, name, scheme, direction,
                        precision, placement, type, type, false, base, 3, false, direct,
                        intr, NONE, cb, blue, pp, {}, {});
}
"""

def main():
    if record.exists():
        stored = json.loads(record.read_text())
        assert stored["timing_job"] == "1357787" and len(stored["variants"]) == 8
        print(json.dumps(stored["variants"]))
        return
    with tempfile.TemporaryDirectory(dir=exp/"artifacts/cache", prefix="exp145-col289-codegen-") as temp:
        tmp = Path(temp)
        tool = "/public/software/compiler/dtk-26.04"
        env = dict(os.environ, HIP_PATH=tool, ROCM_PATH=tool, HIP_PLATFORM="amd", TMPDIR=temp,
                   PATH=tool+"/bin:"+os.environ["PATH"],
                   LD_LIBRARY_PATH=":".join((tool+"/hip/lib", tool+"/dcc/comgr/lib64", tool+"/lib")))
        source = tmp/"generate.cpp"
        source.write_text((factory/"rocfft_aot_helper.cpp").read_text().split("struct WorkItem",1)[0] + cpp)
        binary = tmp/"generate"
        obj = tmp/"generate.o"
        cc = next(x for x in json.loads((build/"compile_commands.json").read_text()) if x["file"].endswith("/rocfft_aot_helper.cpp"))
        compile_cmd = shlex.split(cc["command"])
        compile_cmd[compile_cmd.index(cc["file"])] = str(source)
        compile_cmd[compile_cmd.index("-o")+1] = str(obj)
        compile_cmd += ["-iquote", str(factory)]
        def checked(args, **kw):
            r = subprocess.run(args, env=env, capture_output=True, timeout=100, **kw)
            if r.returncode:
                raise RuntimeError(str(args[0])+": "+(r.stderr+r.stdout)[:2500].decode(errors="replace"))
            return r
        checked(compile_cmd, cwd=cc["directory"])
        args = shlex.split((library/"CMakeFiles/rocfft_aot_helper.dir/link.txt").read_text())
        idx = next(i for i,s in enumerate(args) if s.endswith("/rocfft_aot_helper.cpp.o"))
        args[idx] = str(obj)
        args[args.index("-o")+1] = str(binary)
        checked(args,cwd=library)
        variants=[]
        for length,bwd,base,direction,inplace in ((52,16,4,-1,1),(121,11,4,-1,1),
                                                (289,7,4,-1,1),(289,7,5,-1,1),
                                                (289,7,4,-1,0),(289,7,5,-1,0),
                                                (289,7,6,-1,0),(289,7,8,1,0)):
            src=checked([str(binary),str(base),str(direction),str(inplace),str(length),str(bwd)],cwd=tmp)
            names=[line for line in src.stderr.decode().splitlines() if line.startswith("fft_rtc_")]
            assert len(names)==1, src.stderr.decode()
            name=names[0]
            source_file, target = tmp/"probe.hip", tmp/"probe.hsaco"
            source_file.write_bytes(src.stdout)
            checked([tool+"/bin/hipcc","--genco","-O3","-std=c++14","-mcumode","-include","hip/hip_runtime.h",
                     "--offload-arch=gfx936:sramecc+:xnack-",str(source_file),"-o",str(target)],cwd=tmp)
            code=target.read_bytes()
            note=elf_note(code)
            py="import msgpack,json,sys; d=msgpack.unpackb(sys.stdin.buffer.read(),raw=False); print(json.dumps(d))"
            metadata=json.loads(checked([sys.executable,"-I","-B","-c",py],input=note,cwd=tmp).stdout)
            kernels=metadata["amdhsa.kernels"]
            matches=[a for a in kernels if a[".name"]==name]
            if len(matches)!=1:
                raise ValueError(f"Resource name mismatch for {name!r}: {[a.get('.name') for a in kernels][:10]!r}")
            k=matches[0]
            wanted=[".vgpr_count",".sgpr_count",".private_segment_fixed_size",".group_segment_fixed_size",
                    ".wavefront_size",".vgpr_spill_count",".sgpr_spill_count",".max_flat_workgroup_size"]
            item=dict(name=name, workgroup=bwd*{52:13,121:11,289:17}[length], transforms_per_block=bwd,
                      twiddle_base=base, source_sha256=sha(src.stdout), code_object_sha256=sha(code),
                      metadata={f:k[f] for f in wanted if f in k})
            variants.append(item)
            print(name,item["metadata"],flush=True)
        val = next((exp/"runs").glob("*-validate-*/device-validation/smoke-9828000-z2z_1d/trace.hipkernel.csv"))
        assert variants[0]["name"] in val.read_text()
        check121=next((exp/"runs").glob("*-validate-*/device-validation/cases-15054336-z2z_1d/trace.hipkernel.csv"))
        assert variants[1]["name"] in check121.read_text()
        out=dict(timing_job="1357787",gpu_target="gfx936:sramecc+:xnack-",
                 description="Offline HIPCC code objects for modelled SBCC variants using the RTC generator and -O3 -std=c++14 -mcumode. Column-52 and column-121 names checked against actual dispatches. Runtime HIPRTC is a separate compiler entry point. Not hardware counters from job 1371897.",
                 compiler=tool,rtc_helper_sha256=sha(rtc.read_bytes()),variants=variants)
        record.parent.mkdir(parents=True,exist_ok=True)
        with record.open("x") as f:
            json.dump(out,f,indent=2); f.write("\n")

if __name__ == "__main__":
    main()
