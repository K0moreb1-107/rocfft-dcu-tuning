"""Register EXP132 numerical/path validation and three-version event measurements."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path('/public/home/zhangkewei/zr')
EXP = ROOT/'experiments/EXP-132'
RECORD = EXP/'records/tasks-20261102'
STEM = 'EXP-132-register-exchange-'
DATE = '20261102'
CONFIGS = ROOT/'configs/experiments'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    assert not path.exists(), str(path)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def config_path(kind):
    return CONFIGS/(STEM+kind+'-'+DATE+'.json')


def run_path(kind):
    return EXP/'runs'/(STEM+kind+'-'+DATE)


def prepare():
    RECORD.mkdir(parents=True, exist_ok=True)
    eligible = read(ROOT/'experiments/EXP-131/records/register-exchange-general-20261102/analysis/eligible-configurations.json')
    ordinary = sorted((r for r in eligible if r['precision'] == 'double'
                       and r['lds_key'] == 65536 and r['scheme'] == 'CS_KERNEL_STOCKHAM'),
                      key=lambda r: r['N'])
    assert len(ordinary) == 65
    expected = {str(r['N']): dict(N=r['N'], tiling='SBRR', factors=r['factors'], tpt=r['tpt'])
                for r in ordinary}
    expected_path = RECORD/'expected-ordinary-configurations.json'
    write(expected_path, expected)
    cases = [dict(N=150, func='z2z_1d', ordinary=True),
             dict(N=77760, func='d2z_1d', targets=[['SBRC',243]])]
    cases += [dict(N=r['N'], func='z2z_1d', ordinary=True) for r in ordinary if r['N'] != 150]
    small_real = [dict(N=n, func=func, full_LDS=(n == 300), targets=[['SBRR',n//2]])
                  for n in (300,2496,4802) for func in ('z2d_1d','d2z_1d')]
    cases += small_real
    cases += [dict(N=n, func=func, targets=[['SBRC',243]] + ([['SBCC',1024]] if n == 497664 else []))
              for n in (77760,81648,497664) for func in ('z2d_1d','d2z_1d')
              if (n,func) != (77760,'d2z_1d')]
    cases += [dict(N=81648, func='z2z_1d', targets=[['SBRC',243]]),
              dict(N=1048576, func='z2z_1d', targets=[['SBCC',1024]])]
    assert len(cases) == len({(c['N'],c['func']) for c in cases}) == 79
    helpers = read(ROOT/'configs/experiments/EXP-131-z2z-speedup-diagnose-20261101.json')['z2z_reason']
    settings = dict(profile='exp132-register-exchange-numerical-path', cases=cases,
                    sample_N=sorted({c['N'] for c in cases}), smoke_cases=cases[:2],
                    expected_configurations=str(expected_path),
                    scope='Every current optimized ordinary kernel; square/rectangular/consecutive, full/half LDS, real directions and aligned/unaligned SBRC tails. Numeric checks and actual dispatched RTC exchanges only.')
    settings.update({key: helpers[key] for key in
                     ('binary','binary_sha256','identity_binary','identity_binary_sha256')})
    scope_path = RECORD/'validation-scope.json'
    write(scope_path, settings)
    cfg = read(run_path('build')/'submit-manifest.json')
    cfg['run_id'] = STEM+'validate-'+DATE
    cfg['resources'] = dict(partition='hx1hdnormal01', cpus=8, time_limit='01:00:00',
                            node_exclusive=True, exclude='a01r4n05', dependency='afterok:1019271')
    script = EXP/'scripts/validate_register_exchange.py'
    inputs = [scope_path, expected_path, EXP/'scripts/validate_generator.py']
    cfg['post_build_validation'] = dict(script=str(script), sha256=sha(script),
        inputs=[dict(path=str(p), sha256=sha(p)) for p in inputs])
    cfg['validation'] = settings
    cfg['existing_build_validation'] = dict(build_record=str(run_path('build')/'build-provenance.json'),
        evidence_record='register-exchange-validation.json', isolated_helpers=True)
    submitted = run_path('build')/'submit-manifest.json'
    cfg['pending_build_validation'] = dict(build_config=str(submitted),
        build_config_sha256=sha(submitted), build_job_id='1019271')
    cfg['acceptance'] = 'Two smoke cases fail fast; complete remaining matrix and aggregate every failure. Strict <1e-9 numerical checks and fixed register permutations in the actually dispatched RTC functions.'
    write(config_path('validate'), cfg)

    measurement = read(ROOT/'configs/experiments/EXP-131-official-full-performance-20261101.json')
    previous = copy.deepcopy(measurement['arms']['candidate'])
    measurement['experiment'] = 'EXP-132'
    measurement['run_id'] = STEM+'performance-'+DATE
    measurement['candidate_branch'] = 'exp-132-register-exchange'
    measurement['resources']['time_limit'] = '03:00:00'
    measurement['arms'] = dict(official=dict(registry_id='install-exp096-official'),
        previous=previous, candidate=dict(build_record=str(run_path('build')/'build-provenance.json')))
    measurement['cases'] += [dict(N=r['N'],func='z2z_1d') for r in ordinary]
    measurement['cases'] += [dict(N=c['N'],func=c['func']) for c in small_real]
    assert len(measurement['cases']) == len({(c['N'],c['func']) for c in measurement['cases']}) == 653
    measurement['case_scope'] = 'All prior 194 N in z2d/d2z/z2z, all 65 newly covered ordinary small kernels, and six real boundary representatives. Includes embedded full-LDS and separate pre/post paths. Default plans; no radix/TPT change or hit-only filtering of prior cases.'
    measurement['comparison_kind'] = 'universal_register_exchange'
    measurement['arm_labels'] = dict(official='官方基线EXP096', previous='优化前EXP131', candidate='通用寄存器交换EXP132')
    measurement['comparison_description'] = 'EXP096 official, EXP131 previous and EXP132 register-exchange candidate. Same exclusive card, adjacent alternating versions, original 10/30 full-transform events.'
    measurement['measurement_conditions']['reference'] = 'EXP096 official / validated EXP131 / EXP132, one exclusive gfx936; 653 cases, 1959 processes, 58770 formal samples.'
    measurement['acceptance'] = 'Start only after independent numerical/actual-path acceptance. Every process must pass strict v3 numerical checks. Preserve all samples and slow cases; report medians, IQR and drift with both previous and official speedups.'
    scope = dict(cases=measurement['cases'], original_big_cases=582, added_ordinary_cases=65,
                 added_real_boundary_cases=6, processes=1959, event_samples=58770,
                 warmups=10, events=30, references=measurement['arms'])
    scope_path = RECORD/'performance-scope.json'
    write(scope_path, scope)
    measurement['coverage_path'] = str(scope_path)
    measurement['coverage_sha256'] = sha(scope_path)
    write(config_path('performance'), measurement)
    print(json.dumps(dict(validation_cases=79, formal_cases=653, processes=1959, event_samples=58770)))


def prepare_queue(validation_config=None):
    validation = read(validation_config or config_path('validate'))
    validation_run = EXP/'runs'/validation['run_id']
    receipt = read(validation_run/'submission.json')
    job = receipt['job'].split(';')[0]
    measurement = read(config_path('performance'))
    resources = dict(measurement['resources'], dependency='afterok:'+job)
    queue = dict(schema_version=1, experiment='EXP-132', run_id=STEM+'queue-'+DATE,
        gpu_arch='gfx936', resources=resources,
        revalidated_measurement=dict(validation_arm='candidate',
            validation_config=str(validation_run/'submit-manifest.json'),
            validation_job_id=job, measurement_config=str(config_path('performance')),
            measurement_config_sha256=sha(config_path('performance'))))
    write(config_path('queue'), queue)
    print(json.dumps(dict(validation_job=job, dependency=resources['dependency'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare','queue'])
    parser.add_argument('--validation-config', type=Path)
    args = parser.parse_args()
    prepare() if args.stage == 'prepare' else prepare_queue(args.validation_config)
