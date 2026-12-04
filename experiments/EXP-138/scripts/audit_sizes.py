"""Rebuild the gfx936 FP64 role11 population and classify recorded timings."""
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import median

ROOT = Path('/public/home/zhangkewei/zr')
EXP = ROOT / 'experiments/EXP-137'
BUILD = EXP / 'artifacts/build/EXP-137-pow2-cc-fallback-20261114'
SRC = ROOT / 'rocm-libraries-rocm-7.2.2/projects/rocfft/library/src'


def percentile(x, f):
    x = sorted(x)
    i = (len(x)-1)*f
    k = int(i)
    return x[k] + (x[min(k+1,len(x)-1)]-x[k])*(i-k)


def population():
    table = (SRC/'node_factory.cpp').read_text().split('NodeFactory::map1DLengthDouble = {',1)[1].split('};',1)[0]
    table = re.sub(r'//[^\n]*|/\*.*?\*/','',table,flags=re.S)
    lengths = dict((int(k),int(v)) for k,v in re.findall(r'\{\s*(\d+)\s*,\s*(\d+)\s*\}',table))
    rc, cc = {}, {}
    for file in sorted((BUILD/'library/src/device').glob('function_pool_init_*.cpp')):
        lines = file.read_text().splitlines()
        for i,line in enumerate(lines):
            key = re.search(r'FMKey\((\d+), 0, rocfft_precision_double, CS_KERNEL_STOCKHAM_BLOCK_(CC|RC), (NONE|TILE_ALIGNED),',line)
            if not key or not re.search(r', 65536\);',line): continue
            args = re.search(r'FFTKernel\(\w+, \{([^}]+)\}, (\d+), (\d+), \{(\d+),0\}, (true|false), (true|false),',lines[i-1])
            assert args,lines[i-1]
            q = int(key[1])
            fs = list(map(int,args[1].split(',')))
            # FFTKernel constructor after threads_per_transform: half_lds, direct_to_from_reg.
            spec = (fs,int(args[2]),int(args[3]),int(args[4]),args[5]=='true',args[6]=='true')
            reg = cc if key[2]=='CC' else rc
            if q in reg: assert reg[q] == spec
            reg[q]=spec
    odd = {q:v for q,v in rc.items() if q%2 and v[1]==1 and v[3]==q//v[0][-1]}
    targets={}
    for half,c in lengths.items():
        q,rem=divmod(half,c)
        if rem or not 65536<=2*half<=2**24 or q not in odd or c not in cc: continue
        _,tpb,_,_,halflds,direct=cc[c]
        div=2 if halflds else 1
        if direct and q>=tpb>=div and c*tpb*16//div<=65536 and q*16<=65536:
            targets[2*half] = (c,q)
    return targets,odd


def process_times(run, targets):
    by_size={}
    for rec in json.loads((run/'processes.json').read_bytes()):
        if rec['N'] not in targets or rec['func']!='z2d_1d' or rec['arm'] not in ['previous','candidate']: continue
        raw=(run/rec['samples']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==rec['samples_sha256']
        check=(run/rec['correctness']).read_bytes()
        assert hashlib.sha256(check).hexdigest()==rec['correctness_sha256']
        row=next(csv.DictReader(check.decode().splitlines()))
        assert row['check']=='PASS' and 0<=float(row['err_a'])<1e-9 and rec['returncode']==0
        samples=list(csv.DictReader(raw.decode().splitlines()))
        assert [int(a['sample_index']) for a in samples]==list(range(1,31))
        vals=[1000*float(a['elapsed_ms']) for a in samples]
        arms=by_size.setdefault(rec['N'],{})
        assert rec['arm'] not in arms
        arms[rec['arm']]=[median(vals),percentile(vals,.25),percentile(vals,.75),100*(median(vals[-10:])/median(vals[:10])-1)]
    data={}
    for n,arms in by_size.items():
        a,b=arms['previous'],arms['candidate']
        unclear=max(abs(a[3]),abs(b[3]))>=5 or max(a[1],b[1])<=min(a[2],b[2])
        data[n]=dict(percent=100*(b[0]/a[0]-1),status='unclear' if unclear else ('slow' if b[0]>a[0] else 'fast'),old_us=a[0],new_us=b[0])
    return data


def main():
    targets,odd=population()
    registered=json.loads((EXP/'records/tasks-20261111/measurement-cases.json').read_bytes())
    expected={r['N']:(r['C'],r['Q']) for r in registered['cases'] if 11 in r['roles']}
    assert targets==expected,(len(targets),len(expected),set(targets)^set(expected))
    first=process_times(EXP/'runs/EXP-137-cc-odd-inverse-rows-performance-20261111',targets)
    second=process_times(EXP/'runs/EXP-137-smooth100-performance-20261116',targets)
    assert first.keys()==targets.keys()
    print(json.dumps(dict(odd=odd, rows=[dict(N=n,C=c,Q=q,first=first[n],second=second.get(n)) for n,(c,q) in sorted(targets.items())])))


if __name__=='__main__':
    main()
