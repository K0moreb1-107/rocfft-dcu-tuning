"""Compile representative terminal row kernels with the gfx936 toolchain and inspect AMDHSA metadata."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
import sys

root = Path.cwd()
exp = root / "experiments/EXP-145"
factory = root / "rocm-libraries-rocm-7.2.2/projects/rocfft/library/src"
old = exp / "artifacts/build/EXP-145-recursive-layout-v2-build-20261208"
lib = old / "library/src"
cache = exp / "artifacts/cache/outer-store-host-20261209"
cache.mkdir(parents=True, exist_ok=True)
tool = "/public/software/compiler/dtk-26.04"
env = dict(os.environ, HIP_PATH=tool, ROCM_PATH=tool, HIP_PLATFORM="amd", TMPDIR=str(cache),
           PATH=tool+"/bin:"+os.environ["PATH"],
           LD_LIBRARY_PATH=":".join((tool+"/hip/lib", tool+"/dcc/comgr/lib64", tool+"/lib")))
entries = json.loads((old / "compile_commands.json").read_text())
def checked(args, **kw):
    run = subprocess.run(args, env=env, capture_output=True, **kw)
    if run.returncode:
        raise RuntimeError(str(args[0])+": "+(run.stderr+run.stdout).decode(errors="replace")[-3500:])
    return run
def compile_object(original, source, target):
    item = next(e for e in entries if e["file"].endswith("/"+original))
    cmd = shlex.split(item["command"])
    cmd[cmd.index(item["file"])] = str(source)
    cmd[cmd.index("-o")+1] = str(target)
    checked(cmd+["-iquote",str(factory)],cwd=item["directory"])
cpp = r"""
int main(int argc, char** argv)
{
    if(argc < 6) return 2;
    const unsigned tpt = std::stoul(argv[1]), rows = std::stoul(argv[2]);
    const int direction = std::stoi(argv[3]);
    const bool packed = std::stoi(argv[4]) != 0;
    std::vector<unsigned> factors;
    for(int i=5; i<argc; ++i) factors.push_back(std::stoul(argv[i]));
    const auto dp=rocfft_precision_double;
    const auto ci=rocfft_array_type_complex_interleaved;
    const auto op=rocfft_placement_notinplace;
    const auto scheme=CS_KERNEL_STOCKHAM;
    const auto reg=DirectRegType::TRY_ENABLE_IF_SUPPORT;
    const auto intr=IntrinsicAccessType::DISABLE_BOTH;
    const auto cb=CallbackType::NONE;
    const auto blue=BluesteinFuseType::BFT_NONE;
    const auto pp=PartialPassType::PPT_NONE;
    StockhamPartialPassParams p;
    StockhamGeneratorSpecs s(factors,{}, {static_cast<unsigned>(dp)}, rows*tpt,PrintScheme(scheme));
    s.threads_per_transform=tpt; s.half_lds=true; s.direct_to_from_reg=true;
    s.static_dim=packed?2:1; s.wgs_is_derived=true; s.packed_rt_output=packed;
    auto name=stockham_rtc_kernel_name(s,s,scheme,direction,dp,op,ci,ci,!packed,0,0,false,reg,intr,NONE,cb,blue,pp,p,{},{});
    std::cerr<<name<<"\n";
    std::cout<<stockham_rtc(s,s,p,nullptr,name,scheme,direction,dp,op,ci,ci,!packed,0,0,false,reg,intr,NONE,cb,blue,pp,{},{});
}
"""
def main():
    here=Path(__file__).resolve()
    meta_source=exp/"records/column289-analysis-20261208/reproduce-code-objects.py"
    mod_spec=importlib.util.spec_from_file_location("exp145_resources",meta_source)
    meta=importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(meta)
    src=cache/"generate.cpp"
    src.write_text((factory/"rocfft_aot_helper.cpp").read_text().split("struct WorkItem",1)[0]+cpp)
    gen_obj=cache/"rtc_stockham_gen.o"; main_obj=cache/"generate.o"; binary=cache/"generate"
    compile_object("rtc_stockham_gen.cpp",factory/"rtc_stockham_gen.cpp",gen_obj)
    compile_object("rocfft_aot_helper.cpp",src,main_obj)
    cmd=shlex.split((lib/"CMakeFiles/rocfft_aot_helper.dir/link.txt").read_text())
    for old_name,target in [("rocfft_aot_helper.cpp.o",main_obj),("rtc_stockham_gen.cpp.o",gen_obj)]:
        pos=next(i for i,x in enumerate(cmd) if x.endswith("/"+old_name))
        cmd[pos]=str(target)
    cmd[cmd.index("-o")+1]=str(binary)
    checked(cmd,cwd=lib)
    cases=[(1859,169,4,[13,11,13]),(1989,153,4,[17,13,9]),(1870,187,4,[17,10,11]),
           (2304,192,2,[6,6,4,4,4]),(3000,300,2,[10,3,10,10]),(4096,256,2,[16,16,16])]
    results=[]
    for n,tpt,rows,factors in cases:
        for size,direction,packed in [(1,-1,False),(rows,-1,True),(rows,1,True)]:
            v=checked([str(binary),str(tpt),str(size),str(direction),str(int(packed)),*map(str,factors)],cwd=cache)
            name=next(l for l in v.stderr.decode().splitlines() if l.startswith("fft_rtc_"))
            code=v.stdout
            assert name.endswith("_packed_rt")==packed
            if packed:
                assert b'output_row' in code and b'last_exchange_input_lane' in code and b'offset_out = output_row' in code
            stem=f"{n}-{size}-{direction}"
            hip=cache/(stem+".hip"); hsaco=cache/(stem+".hsaco");hip.write_bytes(code)
            checked([tool+"/bin/hipcc","--genco","-O3","-std=c++14","-mcumode","-include","hip/hip_runtime.h",
                     "--offload-arch=gfx936:sramecc+:xnack-",str(hip),"-o",str(hsaco)],cwd=cache)
            co=hsaco.read_bytes()
            decode="import msgpack,json,sys; print(json.dumps(msgpack.unpackb(sys.stdin.buffer.read(), raw=False)))"
            metadata=json.loads(checked([sys.executable,"-I","-B","-c",decode],input=meta.elf_note(co),cwd=cache).stdout)
            k=next(q for q in metadata["amdhsa.kernels"] if q[".name"]==name)
            fields=[".vgpr_count",".sgpr_count",".private_segment_fixed_size",".vgpr_spill_count",".sgpr_spill_count",".max_flat_workgroup_size"]
            results.append(dict(length=n,rows=size,direction=direction,name=name,threads=tpt*size,
                                dynamic_lds_bytes=n*size*8,metadata={f:k[f] for f in fields if f in k},
                                code_object_sha256=hashlib.sha256(co).hexdigest(),source_sha256=hashlib.sha256(code).hexdigest()))
            print(n,size,direction,results[-1]['metadata'],flush=True)
    (here.parent/"offline-code-objects.json").write_text(json.dumps(results,indent=2)+"\n")
if __name__=="__main__":
    main()
