"""Supplement EXP131 acceptance with default ordinary-complex numerical/path evidence."""
import argparse
import datetime
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path('/public/home/zhangkewei/zr')
sys.path[:0]=[str(ROOT/'experiments/EXP-131/scripts'),str(ROOT)]
import validate_radix_arithmetic as radix
radix.load_runtime()
mgr=radix.mgr
run=radix.run
write=radix.write
CaseError=radix.CaseError
PROFILE='exp131-official-full-complex-supplement'


def check_sources(text,names,expected):
    blocks=radix.kernel_blocks(text)
    checked=[]
    for name in dict.fromkeys(names):
        match=re.search(r'_factors_([0-9_]+)_wgs_',name)
        factors=[int(v) for v in match[1].split('_')] if match else []
        targets=set(factors).intersection(radix.RADICES)
        if name not in blocks:
            mgr.require(not targets,'actual optimized kernel has no RTC source: '+name)
            checked.append(dict(kernel=name,factors=factors,functions=[]))
            continue
        mgr.require(len(set(blocks[name]))==1,'ambiguous actual RTC source: '+name)
        source=blocks[name][0]
        values=radix.tokens(source)
        definitions=radix.butterfly_definitions(values)
        calls=radix.calls_outside_butterflies(values,definitions)
        functions=[]
        for r in radix.RADICES:
            function='FwdRad%dB1'%r
            if r not in targets and not calls.get(function):
                continue
            mgr.require(calls.get(function,0)>0,'no actual forward call: '+function)
            mgr.require(function in definitions and definitions[function]['body']==expected[function],
                        'actual forward arithmetic differs: '+function)
            functions.append(dict(radix=r,function=function,generated_calls=calls[function],
                                  body_token_sha256=radix.token_sha(expected[function])))
        checked.append(dict(kernel=name,factors=factors,functions=functions,
                            rtc_source_sha256=hashlib.sha256(source.encode()).hexdigest()))
    return checked


def trace_case(binary,n,env,folder,expected):
    profile=folder/'profile'
    data=folder/'metadata'
    harness=profile/'harness'
    for path in (harness,profile/'data',data):path.mkdir(parents=True)
    selected=dict(env,FFT_TEST_OUT=str(harness),ROCFFT_LAYER='40',
                  ROCFFT_LOG_PLAN_PATH=str(data/'plan.txt'),ROCFFT_LOG_RTC_PATH=str(data/'rtc.txt'))
    run([mgr.DTK+'/bin/hipprof','--hip-trace','--trace-args','--output-type','0',
         '-o',profile/'trace','-d',profile/'data',binary,n,1,'z2z_1d'],selected,profile,'trace')
    child=re.search(r'exited with status:\s*(\d+)',(profile/'trace.err').read_text())
    numerical=radix.read_numerical_outputs(harness,n,'z2z_1d',int(child[1]) if child else None)
    try:
        launches,dispatch=radix.inspect_dispatch((data/'plan.txt').read_text(),
            json.loads((profile/'trace.json').read_text())['traceEvents'],'z2z_1d')
        names=[e['name'] for e in launches]
        sources=check_sources((data/'rtc.txt').read_text(),names,expected)
    except Exception as error:
        raise CaseError('dispatch/source',str(error)) from error
    return dict(N=n,func='z2z_1d',check=numerical),dict(N=n,func='z2z_1d',actual_names=names,
                                                                   dispatch=dispatch,source=sources)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('config','build-record','run','build','cache'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--helpers',type=Path)
    args=parser.parse_args()
    cfg=mgr.load(args.config)
    settings=cfg['validation']
    mgr.require(settings['profile']==PROFILE,'wrong supplemental validation profile')
    built=json.loads(args.build_record.read_text())
    install=mgr.inside(built['arm']['install'])
    library=install/'lib/librocfft.so.0.1'
    previous=mgr.inside(settings['real_validation'])
    real=json.loads(previous.read_text())
    mgr.require(real.get('complete') is True and real['library_sha256']==built['arm']['library_sha256'],
                'real-path evidence does not accept this candidate library')
    folder=args.run/'complex-validation'
    folder.mkdir()
    helpers=args.helpers or args.cache/'helpers'
    helpers.mkdir(parents=True,exist_ok=True)
    env=mgr.environment(args.cache)
    env['FFT_TEST_ITERS']='30'
    selected=dict(env,LD_PRELOAD=str(library),
                  LD_LIBRARY_PATH=str(install/'lib')+':'+env['LD_LIBRARY_PATH'])
    started=time.monotonic()
    record=dict(complete=False,formal=False,profile=PROFILE,source_commit=built['arm']['source_commit'],
                library_sha256=built['arm']['library_sha256'],numerical=[],dispatch=[],failures=[],
                reused_real_validation=dict(path=str(previous),sha256=mgr.common.sha(previous),
                                            numerical=len(real['numerical']),dispatch=len(real['dispatch'])),
                start=datetime.datetime.now(datetime.timezone.utc).isoformat())
    def save():
        record['elapsed_seconds']=time.monotonic()-started
        write(args.run/'official-full-validation.json',record)
    try:
        expected,record['submitted_headers']=radix.submitted_functions(cfg)
        identity=helpers/'device-identity'
        binary=helpers/'measurement-v3'
        for output,source,flags in [
            (identity,ROOT/'tools/fft_measurement/device_identity.cpp',[]),
            (binary,ROOT/'tools/fft_measurement'/radix.contract.SOURCE_NAME,
             ['-I'+str(install/'include'),'-L'+str(install/'lib'),'-Wl,-rpath,'+str(install/'lib'),'-lrocfft','-lstdc++fs'])]:
            run([mgr.DTK+'/bin/hipcc','-O2','-std=c++17','--offload-arch=gfx936','-mcumode',
                 source,*flags,'-o',output],env,folder,'compile-'+output.name)
        gpu=json.loads(subprocess.check_output([str(identity)],env=env,text=True))
        mgr.require(gpu['count']==1 and gpu['arch'].split(':')[0]=='gfx936','single gfx936 required')
        record['gpu']=gpu
        smoke=settings['smoke_N']
        sequence=[(n,True) for n in smoke]+[(n,False) for n in settings['sample_N'] if n not in smoke]
        for n,is_smoke in sequence:
            try:
                numerical,dispatch=trace_case(binary,n,selected,folder/(str(n)+'-z2z_1d'),expected)
                record['numerical'].append(numerical)
                record['dispatch'].append(dispatch)
                print('COMPLEX_CHECK_PASS',n,flush=True)
            except Exception as error:
                record['failures'].append(dict(N=n,func='z2z_1d',stage=getattr(error,'stage','case'),
                    error=type(error).__name__,message=str(error),returncode=getattr(error,'returncode',None)))
                if is_smoke:
                    save()
                    raise RuntimeError('complex representative smoke failed') from error
            save()
        coverage={f['function'] for c in record['dispatch'] for s in c['source'] for f in s['functions']}
        record['radix_coverage']=sorted(coverage)
        mgr.require(not record['failures'] and len(record['numerical'])==len(settings['sample_N']),
                    'complex representative failures: '+str(record['failures']))
        mgr.require(coverage=={'FwdRad%dB1'%r for r in radix.RADICES},'incomplete actual complex radix coverage')
        radix.finish(record,built,gpu,env,library,identity)
    except Exception as error:
        record['failure']=dict(error=type(error).__name__,message=str(error))
        raise
    finally:save()
    print(json.dumps(dict(complete=True,radix_coverage=record['radix_coverage'],numerical=len(record['numerical']))))


if __name__=='__main__':main()
