"""Generate the old and new kernels for every default gfx936 odd-row geometry."""
import concurrent.futures
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT/'experiments/EXP-138'
BASE = ROOT/'experiments/EXP-137'
REC = EXP/'records/paired-rows'
ART = EXP/'artifacts/preflight/paired-rows'
BUILD = BASE/'artifacts/build/EXP-137-pow2-cc-fallback-20261114'
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('previous_preflight', BASE/'scripts/preflight.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
old.ART = ART


def generate(population):
    commands = json.loads((BUILD/'compile_commands.json').read_bytes())
    probe = (BASE/'scripts/probe_generator.cpp').read_text()
    shapes = []
    for case in population:
        n,c,q = (case[k] for k in ('N','C','Q'))
        row = next(line for line in probe.splitlines() if f'"q{q}-odd"' in line)
        row = re.sub(r'"q\d+-odd"',f'"n{n}"',row)
        row = re.sub(r'PackedOddInverseRows, \d+,',f'PackedOddInverseRows, {c},',row)
        shapes.append(row)
    anchor = 'const ProbeCase   cases[]   = {'
    assert probe.count(anchor)==1
    probe = probe.replace(anchor, anchor+'\n'+'\n'.join(shapes))
    source = ART/'probe.cpp'
    source.write_text(probe)
    unit = 'rtc_stockham_gen.cpp'
    old.compile_host(commands,unit,ART/'probe.o',source)
    old.compile_host(commands,unit,ART/(unit+'.o'))
    lib=BUILD/'library/src'
    rtc=lib/'CMakeFiles/rocfft-rtc-gen.dir'
    orig=rtc/(unit+'.o')
    other=sorted(p for p in rtc.glob('*.o') if p!=orig)
    other+=sorted((lib/'CMakeFiles/rocfft-rtc-common.dir').rglob('*.o'))
    other+=sorted((lib/'device/generator/CMakeFiles/generator.dir').glob('*.o'))
    for label,obj in [('old',orig),('new',ART/(unit+'.o'))]:
        binary=ART/('generate-'+label)
        folder=ART/label
        folder.mkdir(exist_ok=True)
        old.run('link-'+label,[old.mgr.DTK+'/bin/hipcc','--offload-arch=gfx936','-mcumode',
                ART/'probe.o',obj,*other,'-pthread','-ldl','-lstdc++fs','-o',binary])
        old.run('gen-'+label,[binary,folder,'candidate'])


def verify_body(body, n, c, q, t, scaled):
    parts=body.split('const unsigned int cc_direct_row = tile_index_in_plane;')[1:]
    assert len(parts)==2
    for part in parts:
        scatter=re.findall(r'lds_real\[([^\n;]+)\] = R\[(\d+)\]\.y;',part)
        stores=re.findall(r'store_cb\(real_pointer\(buf_out\),([^,]+),([^,]+), store_cb_data, nullptr\);',part)
        assert len(scatter)==q//t and len(stores)==2*q//t, (n,scatter[:1],stores[:2])
        # Evaluate every emitted affine index, including both sides of the wrap lane.
        def compile_expr(txt):
            txt=txt.strip()
            if '?' in txt:
                cond,arms=txt.split('?')
                yes,no=arms.split(':')
                txt=f'({yes} if {cond} else {no})'
            assert re.fullmatch(r'[\w\s()+*<>-]+',txt),txt
            return eval('lambda cc_direct_lane,cc_direct_row: '+txt, {'__builtins__':{}})
        lastscatter=part.index(scatter[-1][0])
        barrier=part.index('__syncthreads();',lastscatter)
        assert part.index('__syncthreads();')<part.index('lds_real[') and barrier<part.index('store_cb(')
        shared={}
        for idx,reg in scatter:
            addr=compile_expr(idx)
            for lane in range(t):
                j=int(reg)*t+lane
                k=addr(lane,0)
                assert k==(j+q//2)%q and k not in shared
                shared[k]=j
        assert len(shared)==q
        for reg in range(q//t):
            x,y=stores[2*reg:2*reg+2]
            assert x[1].strip()==f'R[{reg}].x'+(' * scale_factor' if scaled else '')
            im=re.fullmatch(r'lds_real\[(.+)\]'+(r' \* scale_factor' if scaled else ''),y[1].strip())
            assert im,(n,y)
            rx,iy,rd=map(compile_expr,[x[0],y[0],im[1]])
            for lane in range(t):
                j=lane+reg*t
                src=shared[rd(lane,0)]
                for row in (0,c-1):
                    assert rx(lane,row)==row+2*c*j
                    assert iy(lane,row)==row+c*((2*src+q)%(2*q))==rx(lane,row)+c


def main():
    ART.mkdir(parents=True,exist_ok=True)
    pop=json.loads((REC/'cross-size.json').read_bytes())
    if '--generated' not in sys.argv:
        generate(pop['rows'])
    controls=[p for p in (ART/'old').glob('*.cpp') if p.name.startswith(('odd-multirow','even-inverse','forward','inverse-column')) or 'baseline' in p.name]
    assert len(controls)==12
    for p in controls:
        assert p.read_bytes()==(ART/'new'/p.name).read_bytes(), p
    for r in pop['rows']:
        n,c,q=(r[k] for k in ('N','C','Q'))
        t=pop['odd'][str(q)][3]
        for suffix in ('','-callback'):
            name=f'n{n}{suffix}.cpp'
            new=old.kernel_body((ART/'new'/name).read_text())
            ref=old.kernel_body((ART/'old'/name).read_text())
            boundary='const unsigned int cc_direct_row = tile_index_in_plane;'
            assert new.split(boundary)[0]==ref.split(boundary)[0]
            verify_body(new,n,c,q,t,bool(suffix))
    jobs=[]
    for n in (75000,1280000,1362944,2725888):
        r=next(x for x in pop['rows'] if x['N']==n)
        for suffix in ('','-callback'):
            jobs.append((r['Q'],r['C'],pop['odd'][str(r['Q'])][3],'paired',bool(suffix),ART/'new'/f'n{n}{suffix}.cpp'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        isa=list(pool.map(old.static_isa,jobs))
    report=dict(shapes=len(pop['rows']),checked_sources=len(pop['rows'])*2,unchanged_controls=len(controls),offline_isa=isa)
    (REC/'host-preflight.json').write_text(json.dumps(report,indent=2)+'\n')
    print('verified',report['shapes'],'shapes;',len(isa),'offline compiles')


if __name__=='__main__':
    main()
