"""Prepare EXP131's separate build, validation and timing submissions."""
from pathlib import Path
import argparse
import hashlib
import json

ROOT=Path('/public/home/zhangkewei/zr')
EXP=ROOT/'experiments/EXP-131'
REC=EXP/'records/implementation-20261101'
CONFIGS=ROOT/'configs/experiments'
STEM='EXP-131-radix-arithmetic-'
DATE='20261101'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def config_path(kind):return CONFIGS/(STEM+kind+'-'+DATE+'.json')


def run_path(kind):return EXP/'runs'/(STEM+kind+'-'+DATE)


def read(path):return json.loads(path.read_text())


def write(path,data):
    assert not path.exists(),str(path)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def base(commit):
    return dict(schema_version=1,experiment='EXP-131',gpu_arch='gfx936',
                starting_stable_tag='stable-main-exp129-cc-generic-clean-20261031',
                starting_stable_commit='842b98916033e212ca9fe0e327381e6d33eb8080',
                starting_experiment_commit='ed2204a1643a617665a01dc0549de1a80d16f7c3',
                candidate_branch='exp-131-radix-arithmetic',
                reference_policy='Reuse the approved EXP129 stable installation.',
                build=dict(component='rocfft',build_id=STEM+DATE,source_repo=str(ROOT),
                           source_dir=str(ROOT/'rocm-libraries-rocm-7.2.2/projects/rocfft'),
                           source_commit=commit,compiler='/public/software/compiler/dtk-26.04/bin/hipcc',
                           cmake=dict(CMAKE_EXPORT_COMPILE_COMMANDS='ON',ROCFFT_CC_REAL_FUSION='ON')))


def prepare_build(commit):
    cfg=base(commit)
    cfg.update(run_id=STEM+'build-'+DATE,
               resources=dict(partition='hx1hdnormal01',cpus=16,time_limit='02:00:00',exclude='a01r4n05'),
               acceptance='Compile five optimized radix headers from the EXP129 stable base; numerical and actual-path validation is a separate task.')
    write(config_path('build'),cfg)
    print(config_path('build'))


def prepare_validation():
    cfg=base(read(config_path('build'))['build']['source_commit'])
    receipt=read(run_path('build')/'submission.json')
    job=receipt['job'].split(';')[0]
    submitted=run_path('build')/'submit-manifest.json'
    script=EXP/'scripts/validate_radix_arithmetic.py'
    scope=dict(profile='exp131-radix-arithmetic-two-checks',
               sample_N=[100000,69938,70304,68600,2725888],smoke_N=[100000,69938],
               scope='All five radix directions, radix-5 half-LDS columns, and a three-stage radix-11 row. Strict numerical correctness and actually dispatched submitted functions.')
    scope_path=REC/'validation-scope.json'
    write(scope_path,scope)
    cfg.update(run_id=STEM+'validate-'+DATE,
               resources=dict(partition='hx1hdnormal01',cpus=8,time_limit='01:00:00',node_exclusive=True,
                              exclude='a01r4n05',dependency='afterok:'+job),
               post_build_validation=dict(script=str(script),sha256=sha(script),
                                          inputs=[dict(path=str(scope_path),sha256=sha(scope_path))]),
               validation=scope,
               existing_build_validation=dict(build_record=str(run_path('build')/'build-provenance.json'),
                                              evidence_record='radix-arithmetic-validation.json',isolated_helpers=True),
               pending_build_validation=dict(build_config=str(submitted),build_config_sha256=sha(submitted),
                                             build_job_id=job),
               acceptance='Strict original DP errors below 1e-9 and the submitted optimized arithmetic in the actual dispatched RTC kernels.')
    write(config_path('validate'),cfg)
    print(config_path('validate'))


def prepare_measurement():
    cfg=read(ROOT/'configs/experiments/EXP-130-boundary-cleanup-performance-20261101-r2.json')
    cfg['experiment']='EXP-131'
    cfg['run_id']=STEM+'performance-'+DATE
    cfg['candidate_branch']='exp-131-radix-arithmetic'
    cfg['arms']['candidate']={'build_record':str(run_path('build')/'build-provenance.json')}
    cfg['comparison_kind']='radix_arithmetic'
    cfg['arm_labels']={'previous':'EXP129 稳定安装','candidate':'EXP131 radix 计算优化'}
    cfg['comparison_description']='EXP129 stable versus the same source with optimized radix-5/10/11/13/17 arithmetic; complete transform events and adjacent alternating processes.'
    cfg['measurement_conditions']['reference']='Approved EXP129 stable installation and EXP131 radix candidate on one exclusive gfx936; adjacent alternating processes.'
    cfg['acceptance']='Start after independent numerical and actual-path validation succeeds. Original default paths, 10 warmups and 30 events; all samples retained, medians only.'
    write(config_path('performance'),cfg)
    submitted=run_path('validate')/'submit-manifest.json'
    receipt=read(run_path('validate')/'submission.json')
    job=receipt['job'].split(';')[0]
    queue=dict(schema_version=1,experiment='EXP-131',run_id=STEM+'queue-'+DATE,gpu_arch='gfx936',
               resources=dict(partition='hx1hdnormal01',cpus=8,time_limit='02:00:00',node_exclusive=True,
                              exclude='a01r4n05',dependency='afterok:'+job),
               revalidated_measurement=dict(validation_arm='candidate',validation_config=str(submitted),
                                            validation_job_id=job,measurement_config=str(config_path('performance')),
                                            measurement_config_sha256=sha(config_path('performance'))))
    write(config_path('queue'),queue)
    print(json.dumps(dict(config=str(config_path('queue')),cases=len(cfg['cases']),processes=2*len(cfg['cases']),
                          samples=60*len(cfg['cases']),dependency=queue['resources']['dependency'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['build','validation','measurement'])
    parser.add_argument('--commit')
    args=parser.parse_args()
    if args.stage=='build':prepare_build(args.commit)
    elif args.stage=='validation':prepare_validation()
    else:prepare_measurement()
