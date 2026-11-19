"""Register EXP139 validation, formal double timing, and bounded lower-precision timing."""
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
EXP = ROOT/'experiments/EXP-139'
SCRIPTS = EXP/'scripts'
REC = EXP/'records/cc-precision'
CFG = ROOT/'configs/experiments'
BUILD_JOB = '1166840'


def path(stage):
    return CFG/('EXP-139-cc-precision-'+stage+'-20261119.json')


def run(stage):
    return EXP/'runs'/path(stage).stem


def read(p):
    return json.loads(p.read_bytes())


def save(p, data):
    if p.exists():
        if read(p) != data:
            raise ValueError('conflicting registration: '+str(p))
        return
    p.write_text(json.dumps(data, indent=2)+'\n')


def entry(p):
    return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def old(stage):
    return read(CFG/('EXP-138-odd-row-paired-'+stage+'-20261118.json'))


def make_matrix():
    sizes=[131072,159720,191664,82944,1280000,2725888]
    shapes={131072:[256,256],159720:[60,1331],191664:[72,1331],82944:[81,512],
            1280000:[1024,625],2725888:[1024,1331]}
    rows=[]
    for n in sizes:
        for direction in ('inverse','forward'):
            for precision in ('fp16','fp32','fp64'):
                shape=shapes[n] if precision=='fp64' or n in (131072,159720,191664) else None
                roles=([6,7] if direction=='forward' else [4,11 if shape[1]%2 else 5]) if shape else []
                rows.append(dict(N=n,precision=precision,direction=direction,cc=shape,roles=roles,
                                 check_register=(n==131072 and direction=='inverse')))
    smoke=[(131072,'fp16','inverse'),(159720,'fp32','inverse')]
    key=lambda r:(r['N'],r['precision'],r['direction'])
    rows.sort(key=lambda r:smoke.index(key(r)) if key(r) in smoke else len(smoke))
    cases=[dict(N=n,func=func) for n in sizes for func in ('z2d_1d','d2z_1d')]
    return dict(smoke_count=2,validation=rows,cases=cases)


def settings():
    base=old('validate')['validation']
    identity=entry(Path(base['identity_binary']))
    assert identity['sha256']==base['identity_binary_sha256']
    return dict(probe=entry(EXP/'artifacts/preflight/gpu-probe/precision_gpu'),identity=identity,
                trace_helper=entry(ROOT/'experiments/EXP-129/scripts/cc_dispatch.py'),
                matrix=entry(REC/'gpu-cases.json'))


def tools_commit():
    tracked=[SCRIPTS/f for f in ('real_precision_gpu.cpp','precision_study.py','validate_precision.py',
                                 'measure_precision.py')]+[REC/'gpu-cases.json',Path(__file__).resolve()]
    files=[str(f.relative_to(ROOT)) for f in tracked]
    def git(*args):
        return subprocess.check_output(['git','-c','core.fsmonitor=false','-c','gc.auto=0',
            '-c','submodule.recurse=false','-c','user.name=Codex','-c','user.email=codex@localhost',
            *args],cwd=ROOT,text=True).strip()
    if git('branch','--show-current')!='exp-139-cc-precision': raise RuntimeError('unexpected branch')
    git('add','--',*files)
    git('diff','--cached','--check','--',*files)
    if git('diff','--cached','--name-only','--',*files):
        git('commit','--only','-m','Register EXP139 actual-dispatch checks and matched precision measurements','--',*files)
    return git('rev-parse','HEAD')


def register():
    matrix=make_matrix()
    save(REC/'gpu-cases.json',matrix)
    source=tools_commit()
    study=settings()
    build=read(run('build')/'submit-manifest.json')
    assert build['build']['source_commit']=='69e23122271946d9d572801153c0ce444d8a20e9'
    assert read(run('build')/'submission.json')['job'].split(';')[0]==BUILD_JOB
    built=read(run('build')/'build-provenance.json')
    assert built['complete'] and built['job_id']==BUILD_JOB
    v=copy.deepcopy(build)
    script=SCRIPTS/'validate_precision.py'
    v.update(run_id=path('validate').stem,
        resources=dict(old('validate')['resources'],dependency='afterok:'+BUILD_JOB,time_limit='01:15:00'),
        existing_build_validation=dict(build_record=str(run('build')/'build-provenance.json'),
                                        evidence_record='precision-validation.json'),
        pending_build_validation=dict(build_config=str(run('build')/'submit-manifest.json'),
          build_config_sha256=entry(run('build')/'submit-manifest.json')['sha256'],build_job_id=BUILD_JOB),
        precision_study=study,acceptance='Check finite analytical error and actual default HIP dispatch for every preregistered case.',
        post_build_validation=dict(script=str(script),sha256=entry(script)['sha256'],
            inputs=[entry(SCRIPTS/'precision_study.py'),entry(SCRIPTS/'real_precision_gpu.cpp'),study['matrix'],study['probe']]))
    save(path('validate'),v)
    prev_record=ROOT/'experiments/EXP-138/runs/EXP-138-odd-row-paired-build-20261118/build-provenance.json'
    prev=read(prev_record)['arm']
    assert prev['source_commit']=='a4c8d5419b0f3b9520fc693aaaaa00de737e5525'
    previous_accept=ROOT/'experiments/EXP-138/runs/EXP-138-odd-row-paired-validate-20261118/post-build-validation.json'
    accepted=read(previous_accept)
    assert accepted['complete'] and accepted['library_sha256']==prev['library_sha256']
    perf=old('performance')
    perf.update(experiment='EXP-139',run_id=path('performance').stem,candidate_branch=build['candidate_branch'],
        cases=matrix['cases'],case_scope='Six selected lengths, both real directions, 1D batch one.',
        coverage_path=study['matrix']['path'],coverage_sha256=study['matrix']['sha256'],
        comparison_kind='cross_precision_cc_selected',comparison_description='Matched EXP136, EXP138 and EXP139 on one GPU.',
        arms=dict(baseline=perf['arms']['baseline'],previous=prev,candidate=dict(build_record=str(run('build')/'build-provenance.json'))),
        arm_labels=dict(baseline='EXP136',previous='EXP138',candidate='EXP139'),
        acceptance='Inspect every case and both comparisons; flag a clear >=10% increase, retain overlapping or drifting cases as inconclusive.')
    perf['measurement_conditions'].update(reference='EXP136 and measured EXP138',geometry='Default plan, no path forcing')
    save(path('performance'),perf)
    return source


def submit(stage,task):
    receipt=run(stage)/'submission.json'
    if not receipt.exists():
        cmd=[sys.executable,'-B',str(ROOT/'manage.py'),task,'--config',str(path(stage))]
        preview=subprocess.check_output(cmd,cwd=ROOT,text=True)
        (REC/(stage+'-preview.json')).write_text(preview)
        subprocess.run(cmd+['--execute'],cwd=ROOT,check=True)
    job=read(receipt)['job'].split(';')[0]
    if not job.isdigit():raise ValueError('invalid receipt')
    print(stage,job,flush=True)
    return job


def queue(source,vjob):
    prereq=dict(validation_config=str(run('validate')/'submit-manifest.json'),validation_job_id=vjob)
    perf=read(path('performance'))
    queue=old('queue')
    queue.update(experiment='EXP-139',run_id=path('queue').stem,
                 resources=dict(perf['resources'],dependency='afterok:'+vjob),
                 revalidated_measurement=dict(prereq,validation_arm='candidate',measurement_config=str(path('performance')),
                                              measurement_config_sha256=entry(path('performance'))['sha256']))
    save(path('queue'),queue)
    study=settings()
    lower=copy.deepcopy(perf)
    script=SCRIPTS/'measure_precision.py'
    inputs=[ROOT/f for f in ('manage.py','jobs/workspace_task.slurm','tools/workspace_manager/manager.py',
             'tools/workspace_manager/diagnostics.py','tools/workspace_manager/revalidate.py',
             'tools/workspace_manager/pending_build_validation.py')]
    inputs.extend([SCRIPTS/'real_precision_gpu.cpp',SCRIPTS/'precision_study.py',REC/'gpu-cases.json'])
    lower.update(run_id=path('low-precision').stem,resources=dict(perf['resources'],dependency='afterok:'+vjob,time_limit='01:30:00'),
                 precision_study=dict(study,acceptance=prereq),
                 diagnostic=dict(script=str(script),sha256=entry(script)['sha256'],inputs=list(map(entry,inputs)),
                                 tool_source_commit=source,reason='Bounded FP16/FP32 native HIP events; retain every sample separately from formal double v3.'),
                 acceptance='FP16 and FP32 independent analytical check, uninstrumented 10/30 timings, identical bounded input per arm.')
    save(path('low-precision'),lower)


if __name__=='__main__':
    source=register()
    if sys.argv[1:]==['submit']:
        validation=submit('validate','validate')
        queue(source,validation)
        timing=submit('queue','measure')
        lower=submit('low-precision','diagnose')
        save(REC/'gpu-submission.json',dict(build=BUILD_JOB,validation=validation,double_performance=timing,
            lower_precision_performance=lower,source=source,matrix_sha256=settings()['matrix']['sha256']))
