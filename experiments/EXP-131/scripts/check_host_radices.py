"""Check the actual production headers against the stable headers and a DFT."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

ROOT=Path('/public/home/zhangkewei/zr')
EXP=ROOT/'experiments/EXP-131'
OUT=EXP/'artifacts/host-radix-check-20261101'
REC=EXP/'records/implementation-20261101'
SRC=ROOT/'rocm-libraries-rocm-7.2.2/projects/rocfft/library/src'


def run(args,label):
    p=subprocess.run(list(map(str,args)),cwd=OUT,capture_output=True,text=True,timeout=180)
    (OUT/(label+'.out')).write_text(p.stdout)
    (OUT/(label+'.err')).write_text(p.stderr)
    if p.returncode:raise RuntimeError(label+': '+p.stderr[-2000:])
    return p.stdout


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    source=(ROOT/'experiments/EXP-130/artifacts/radix5-10-scope-20261101-r4/radix5-cpu.cpp').read_text()
    preamble=source[:source.index('#define C5QA')]
    tests=source[source.index('template<class U> bool check'):]
    constants=(SRC/'device/kernels/butterfly_constant.h').read_text()
    results=[]
    for radix in [5,10,11,13,17]:
        test=tests.replace('constexpr int R = 5;','constexpr int R = %d;'%radix)
        def call(match):
            namespace,direction,args=match.groups()
            array=re.search(r'&(\w+)\[',args)[1]
            return '%s::%sRad%dB1(%s)'%(namespace,direction,radix,', '.join('&%s[%d]'%(array,j) for j in range(radix)))
        test=re.sub(r'(before|after)::(Fwd|Inv)Rad5B1\(([^)]*)\)',call,test)
        macro='C5' if radix in [5,10] else 'Q%d'%radix
        const='\n'.join(line for line in constants.splitlines() if line.startswith('#define '+macro))
        old=(EXP/('source/baseline-headers/radix_%d.h'%radix)).read_text()
        header=SRC/('device/generator/rtc_radix_functions/radix_%d.h'%radix)
        new=header.read_text()
        cpp=OUT/('radix%d-cpu.cpp'%radix)
        cpp.write_text(preamble+const+'\nnamespace before {\n'+old+'\n}\nnamespace after {\n'+new+'\n}\n'+test)
        run(['g++','-O3','-std=c++17',cpp,'-o',OUT/('radix%d-cpu'%radix)],'radix%d-compile'%radix)
        numerical=json.loads(run([OUT/('radix%d-cpu'%radix)],'radix%d-test'%radix))
        assert all(item['passed'] for item in numerical)
        result=dict(radix=radix,header=str(header),header_sha256=hashlib.sha256(header.read_bytes()).hexdigest(),
                    source=str(cpp),source_sha256=hashlib.sha256(cpp.read_bytes()).hexdigest(),numerical=numerical)
        results.append(result)
        print('CPU_PASS',radix,json.dumps(numerical),flush=True)
    evidence=dict(complete=True,gpu_execution=False,results=results,
                  transforms=sum(t['transforms'] for r in results for t in r['numerical']),
                  roundtrips=sum(t['roundtrips'] for r in results for t in r['numerical']))
    (REC/'host-radix-checks.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print('COMPLETE',evidence['transforms'],evidence['roundtrips'],flush=True)


if __name__=='__main__':main()
