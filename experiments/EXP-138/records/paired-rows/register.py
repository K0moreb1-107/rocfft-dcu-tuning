"""Register an independent build, validation and matched three-version timing."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path('/public/home/zhangkewei/zr')
EXP=ROOT/'experiments/EXP-138'
REC=EXP/'records/paired-rows'
OLD=ROOT/'experiments/EXP-137'
CFG=ROOT/'configs/experiments'
BRANCH='exp-138-odd-row-paired-stores'
STEM='EXP-138-odd-row-paired'
FILES=['rocm-libraries-rocm-7.2.2/projects/rocfft/library/src/device/generator/stockham_gen_cc_real_rows.h',
       'VKFFT_ROCFFT_OPTIMIZATION_DIRECTIONS.md']


def read(f):
    return json.loads(f.read_bytes())


def save(f,obj):
    data=json.dumps(obj,indent=2,ensure_ascii=False)+'\n'
    if f.exists() and f.read_text()!=data:
        raise ValueError('conflicting registration: '+str(f))
    if not f.exists(): f.write_text(data)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def entry(f):
    return dict(path=str(f),sha256=sha(f))


def git(*args):
    return subprocess.check_output(['git','-c','core.fsmonitor=false','-c','gc.auto=0',
        '-c','submodule.recurse=false','-c','user.name=Codex','-c','user.email=codex@localhost',*args],
        cwd=ROOT,text=True).strip()


def commit(files,message):
    paths=[str(Path(f).relative_to(ROOT)) if Path(f).is_absolute() else str(f) for f in files]
    git('add','--',*paths)
    git('diff','--cached','--check','--',*paths)
    if git('diff','--cached','--name-only','--',*paths):
        git('commit','--only','-m',message,'--',*paths)
    return git('rev-parse','HEAD')


def tag(task):
    return STEM+'-'+task+'-20261118'


def config(task):
    return CFG/(tag(task)+'.json')


def frozen(task):
    return EXP/'runs'/tag(task)/'submit-manifest.json'


def old_config(task):
    return read(CFG/('EXP-137-cc-odd-inverse-rows-'+task+'-20261111.json'))


def register():
    assert git('branch','--show-current')==BRANCH
    host=read(REC/'host-preflight.json')
    assert host['checked_sources']==126 and host['unchanged_controls']==12 and len(host['offline_isa'])==8
    template=read(OLD/'records/tasks-20261111/measurement-cases.json')['cases']
    key=lambda v:(v['N'],v['func'])
    smoke=[(2725888,'z2d_1d'),(1280000,'z2d_1d')]
    cases=sorted(template,key=lambda v:smoke.index(key(v)) if key(v) in smoke else len(smoke))
    assert len(cases)==len(set(map(key,cases)))==66
    save(REC/'cases.json',dict(smoke_count=2,cases=cases))
    deps=read(OLD/'records/tasks-20261111/validation-dependencies.json')['dependencies']
    deps.append(entry(OLD/'scripts/validate_odd_inverse_cc.py'))
    assert all(sha(Path(d['path']))==d['sha256'] for d in deps)
    save(REC/'validation-dependencies.json',dict(dependencies=deps))
    ledger=ROOT/FILES[1]
    marker='## EXP-138'
    if marker not in ledger.read_text():
        with ledger.open('a') as f:
            f.write('\n\n### EXP-137 慢点归因（1157103）\n\n2,725,888 点 z2d 的 role11 写回配对映射，两轮地址对照均追回约 28 微秒。详见 experiments/EXP-137/runs/EXP-137-odd-row-store-diagnose-20261118/odd-row-result.json。\n\n')
            f.write(marker+' 奇数行逆变换配对写回（2026-11-18）\n\n'+
                    '从 EXP-137 f253add5 继续，以同卡 EXP-136、EXP-137 为对照。63 个默认命中尺寸和 3 个原路径对照。实现、逐尺寸审计、验收与任务记录见 experiments/EXP-138/records/paired-rows/。\n')
    tracked=[*FILES,*sorted((EXP/'scripts').glob('*.py')),REC/'register.py',REC/'implementation.md',
             REC/'cross-size.json',REC/'host-preflight.json',REC/'cases.json',REC/'validation-dependencies.json']
    source=commit(tracked,'EXP138 rotate odd inverse row values in LDS before paired standard-layout stores')
    build=old_config('build')
    build.update(experiment='EXP-138',candidate_branch=BRANCH,starting_experiment_commit='f253add5f15660113cd485e84cffca3d6be16415',
                 reference_policy='EXP137 d6561377 (previous) and EXP136 c8e5deaf (reference).',run_id=tag('build'),
                 acceptance='Pure build of the general paired odd-row output. Validate default dispatch and standard-output correctness in a separate job.')
    build['build'].update(build_id=tag('build'),source_commit=source)
    save(config('build'),build)
    perf=old_config('performance')
    ref=read(OLD/'runs/EXP-137-smooth100-performance-20261116/submit-manifest.json')['arms']
    perf.update(experiment='EXP-138',candidate_branch=BRANCH,run_id=tag('performance'),cases=[dict(N=x['N'],func=x['func']) for x in cases],
                arms=dict(baseline=ref['previous'],previous=ref['candidate'],candidate=dict(build_record=str(frozen('build').parent/'build-provenance.json'))),
                arm_labels=dict(baseline='EXP136',previous='EXP137',candidate='EXP138'),
                case_scope='All 63 eligible default odd inverse CC sizes plus three original-path controls.',
                coverage_path=str(REC/'cases.json'),coverage_sha256=sha(REC/'cases.json'),
                comparison_kind='general_paired_odd_inverse_output',
                comparison_description='EXP136, EXP137 and EXP138 on one exclusive gfx936, adjacent alternating order.',
                acceptance='Review every clear slowdown vs both references. Recover the known target vs EXP137 to the EXP136 range; reject any new clear >=10% latency increase, retain unclear cases and all raw samples.')
    perf['measurement_conditions']['reference']='EXP136 and EXP137 on the same allocation.'
    save(config('performance'),perf)
    print('source commit',source,'timing',3*len(cases),'processes',3*30*len(cases),'events',flush=True)


def managed(stage,task):
    output=EXP/'runs'/tag(stage)
    if (output/'submission.json').exists():
        return str(read(output/'submission.json')['job']).split(';')[0]
    if (output/'submission-failed.json').exists():
        raise RuntimeError('inspect rejected submission before retry '+str(output))
    cmd=[sys.executable,'-B',str(ROOT/'manage.py'),task,'--config',str(config(stage))]
    preview=subprocess.check_output(cmd,cwd=ROOT,text=True)
    (REC/(stage+'-preview.json')).write_text(preview)
    raw=subprocess.check_output(cmd+['--execute'],cwd=ROOT,text=True)
    receipt=read(output/'submission.json')
    job=str(receipt['job']).split(';')[0]
    assert job.isdigit()
    print(stage,job,flush=True)
    return job


def submit():
    bjob=managed('build','build')
    val=read(config('build'))
    base=old_config('validate')
    rv=base['validation']
    matrix=REC/'cases.json'
    deps=REC/'validation-dependencies.json'
    rv.update(profile='EXP138-paired-odd-rows',matrix=str(matrix),matrix_sha256=sha(matrix),
              dependency_manifest=str(deps),dependency_manifest_sha256=sha(deps),case_count=66,build_job_id=bjob)
    val.update(run_id=tag('validate'),resources=dict(base['resources'],dependency='afterok:'+bjob,time_limit='00:45:00'),
               acceptance='Two numerical and default-path smoke cases, then all eligible and three controls.',
               existing_build_validation=dict(build_record=str(frozen('build').parent/'build-provenance.json'),evidence_record='paired-row-validation.json'),
               pending_build_validation=dict(build_config=str(frozen('build')),build_config_sha256=sha(frozen('build')),build_job_id=bjob),
               validation=rv,post_build_validation=dict(script=str(EXP/'scripts/validate_paired_rows.py'),
                   sha256=sha(EXP/'scripts/validate_paired_rows.py'),inputs=[entry(matrix),entry(deps)]))
    save(config('validate'),val)
    vjob=managed('validate','validate')
    queue=old_config('queue')
    queue.update(experiment='EXP-138',run_id=tag('queue'))
    queue['resources']['dependency']='afterok:'+vjob
    queue['revalidated_measurement'].update(validation_config=str(frozen('validate')),validation_job_id=vjob,
        measurement_config=str(config('performance')),measurement_config_sha256=sha(config('performance')))
    save(config('queue'),queue)
    pjob=managed('queue','measure')
    save(REC/'submission.json',dict(build=bjob,validate=vjob,performance=pjob,comparison=['EXP136','EXP137','EXP138'],cases=66,processes=198,samples=5940))


if __name__=='__main__':
    if sys.argv[1:] == ['register']: register()
    elif sys.argv[1:] == ['submit']: submit()
    else: raise SystemExit('use register or submit')
