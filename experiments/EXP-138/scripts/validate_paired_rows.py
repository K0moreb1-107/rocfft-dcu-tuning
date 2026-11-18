"""Numerical and default-dispatch check for the paired odd-row output."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'experiments/EXP-137/scripts')]
from validate_odd_inverse_cc import trace_case, finish, write, mgr


def main():
    cli=argparse.ArgumentParser()
    for key in ('config','build-record','run','build','cache'):
        cli.add_argument('--'+key,type=Path,required=True)
    args=cli.parse_args()
    cfg=mgr.load(args.config)
    settings=cfg['validation']
    built=json.loads(args.build_record.read_bytes())
    mgr.require(built['complete'] and built['experiment']=='EXP-138' and
                built['job_id']==settings['build_job_id'],'wrong build')
    arm=built['arm']
    library=mgr.inside(Path(arm['install'])/'lib/librocfft.so.0.1')
    binary=mgr.inside(settings['binary'])
    identity=mgr.inside(settings['identity_binary'])
    matrix=mgr.inside(settings['matrix'])
    for file,digest in [(library,arm['library_sha256']), (binary,settings['binary_sha256']),
                        (identity,settings['identity_binary_sha256']), (matrix,settings['matrix_sha256'])]:
        mgr.require(mgr.common.sha(file)==digest,'changed validation input: '+str(file))
    deps=mgr.inside(settings['dependency_manifest'])
    mgr.require(mgr.common.sha(deps)==settings['dependency_manifest_sha256'],'dependency manifest differs')
    for item in json.loads(deps.read_bytes())['dependencies']:
        mgr.require(mgr.common.sha(mgr.inside(item['path']))==item['sha256'],'changed dependency '+item['path'])
    env=mgr.environment(args.cache)
    env.update(LD_PRELOAD=str(library),LD_LIBRARY_PATH=str(library.parent)+':'+env['LD_LIBRARY_PATH'],FFT_TEST_ITERS='30')
    gpu=json.loads(subprocess.check_output([identity],env=env))
    mgr.require(gpu['count']==1 and gpu['arch'].split(':')[0]=='gfx936','expected one gfx936')
    linked=subprocess.check_output(['ldd',str(binary)],env=env,text=True)
    (args.run/'ldd.txt').write_text(linked)
    libs={Path(x.split('=>')[-1].split()[0]).resolve() for x in linked.splitlines() if 'librocfft.so' in x}
    mgr.require('not found' not in linked and libs=={library},'wrong loaded library')
    cases=json.loads(matrix.read_bytes())['cases']
    rec=dict(complete=False,formal=False,gpu=gpu,source_commit=arm['source_commit'],
             library_sha256=arm['library_sha256'],numerical=[],dispatch=[],failures=[])
    out=args.run/'paired-row-validation.json'
    for i,case in enumerate(cases):
        n,func=case['N'],case['func']
        folder=args.run/f'{n}-{func}'
        try:
            check,dispatch=trace_case(binary,case,env,folder)
            if case['roles'][-1]==11:
                name=dispatch['actual_names'][-1]
                code=(folder/'metadata/rtc.txt').read_text()
                blobs=set(re.findall(r'^// ROCFFT_RTC_BEGIN '+re.escape(name)+r'\n(.*?)^// ROCFFT_RTC_END '+re.escape(name)+r'$',code,re.M|re.S))
                mgr.require(len(blobs)==1,'missing or ambiguous row source')
                body=blobs.pop().rsplit('extern "C" __global__',1)[-1].split('const unsigned int cc_direct_row = tile_index_in_plane;',1)[1]
                mgr.require(re.search(r'lds_real\[[^;]+\] = R\[0\]\.y;',body) and
                            re.search(r'store_cb\(real_pointer\(buf_out\),[^,]+,lds_real\[',body),
                            'dispatched row lacks paired LDS output')
            rec['numerical'].append(check)
            rec['dispatch'].append(dispatch)
        except Exception as exc:
            rec['failures'].append(dict(N=n,func=func,stage=getattr(exc,'stage','paired-output'),
                                        error=str(exc),returncode=getattr(exc,'returncode',None) or 1))
        write(out,rec)
        if i<2 and rec['failures']:
            raise RuntimeError('representative case failed: '+str(rec['failures']))
    mgr.require(not rec['failures'] and len(rec['dispatch'])==len(cases),'validation failures: '+str(rec['failures']))
    finish(rec,built,gpu,env,library,identity)
    write(out,rec)


if __name__=='__main__':
    main()
