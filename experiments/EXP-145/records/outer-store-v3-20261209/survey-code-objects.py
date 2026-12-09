"""Check the two directions of each real row shape admitted by the host planning rules."""
import concurrent.futures
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

exp=Path("experiments/EXP-145").resolve()
rec=exp/"records/outer-store-v3-20261209"
cache=exp/"artifacts/cache/outer-store-host-20261209"
pre=importlib.util.spec_from_file_location("outer_codegen",rec/"check-codegen.py")
cg=importlib.util.module_from_spec(pre); pre.loader.exec_module(cg)
ms=importlib.util.spec_from_file_location("amdhsa_metadata",exp/"records/column289-analysis-20261208/reproduce-code-objects.py")
meta=importlib.util.module_from_spec(ms); ms.loader.exec_module(meta)
tool=cg.tool
tables=sorted((cg.old/"library/src/device").glob("function_pool_init_*.cpp"))
pool={}
for tbl in tables:
    lines=tbl.read_text().splitlines()
    for i,line in enumerate(lines):
        m=re.search(r'FMKey\((\d+), 0, rocfft_precision_double, CS_KERNEL_STOCKHAM, NONE.*function_maps\), (\d+)\);',line)
        if not m or int(m[2])>65536:continue
        n=int(m[1])
        if n in pool and pool[n][0]>=int(m[2]):continue
        a=re.search(r'FFTKernel\(\w+, \{([\d,]+)\}, (\d+), (\d+), \{(\d+),0\}, (\w+), (\w+),',lines[i-1])
        assert a
        pool[n]=(int(m[2]),list(map(int,a[1].split(','))),int(a[4]),int(a[2]),a[5]=='true',a[6]=='true')
def resources(n,tpt,factors,rows,direction):
    stem=f"survey-{n}-{rows}-{direction}"
    obj=cache/(stem+".hsaco")
    if not obj.is_file():
        src=cg.checked([str(cache/"generate"),str(tpt),str(rows),str(direction),"1",*map(str,factors)],cwd=cache)
        hip=cache/(stem+".hip");hip.write_bytes(src.stdout)
        cg.checked([tool+"/bin/hipcc","--genco","-O3","-std=c++14","-mcumode","-include","hip/hip_runtime.h",
                    "--offload-arch=gfx936:sramecc+:xnack-",str(hip),"-o",str(obj)],cwd=cache)
    binary=obj.read_bytes()
    note=meta.elf_note(binary)
    decode="import msgpack,json,sys; print(json.dumps(msgpack.unpackb(sys.stdin.buffer.read(), raw=False)))"
    kernels=json.loads(cg.checked([sys.executable,"-I","-B","-c",decode],input=note,cwd=cache).stdout)["amdhsa.kernels"]
    k=next(q for q in kernels if q[".name"].endswith("_packed_rt"))
    factors_token = "_".join(map(str, factors))
    tag = f"_len_{n}_factors_{factors_token}_wgs_{tpt*rows}_tpt_{tpt}_"
    assert tag in k[".name"], (tag, k[".name"])
    return dict(vgpr=k[".vgpr_count"],private_bytes=k[".private_segment_fixed_size"],vgpr_spills=k[".vgpr_spill_count"],
                sgpr_spills=k[".sgpr_spill_count"],sha256=hashlib.sha256(binary).hexdigest())
def one(shape):
    n,tpt,f=shape["n"],shape["tpt"],shape["factors"]
    assert pool[n][1:]==(f,tpt,1,True,True)
    out=dict(n=n,tpt=tpt,factors=f,cases=shape['cases'],tested={})
    for rows in (4,2):
        if tpt*rows>1024 or 8*n*rows>65536:continue
        both={str(d):resources(n,tpt,f,rows,d) for d in (-1,1)}
        out["tested"][str(rows)]=both
        if all(not any(v[k] for k in ("private_bytes","vgpr_spills","sgpr_spills")) for v in both.values()):
            out["largest_clean_tile"]=rows;break
    else:out["largest_clean_tile"]=0
    print(n,out["largest_clean_tile"],flush=True)
    return out
if __name__=="__main__":
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        records=list(ex.map(one,json.loads((rec/"row-shapes.json").read_text())))
    out=dict(architecture="gfx936:sramecc+:xnack-",table_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in tables},rows=records)
    (rec/"row-resource-survey.json").write_text(json.dumps(out,indent=2)+"\n")
