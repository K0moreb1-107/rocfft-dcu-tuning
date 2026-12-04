"""Prepare and preview the user-requested fresh 125-size TRTRT comparison."""
import argparse
import copy
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


ROOT = Path('/public/home/zhangkewei/zr')
EXP = ROOT / 'experiments/EXP-133'
REC = EXP / 'records/expanded-125-20261104'
SCRIPTS = EXP / 'scripts'
CONFIG = ROOT / 'configs/experiments'
PREFIX = 'EXP-133-trtrt-125'
SCOPE = '125 default TRTRT sizes: retain the original 25 and add 100 new sizes; retime both versions and both real directions, preserving native decomposition and tuning.'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def preview(task, path, label):
    p = subprocess.run(['python3', 'manage.py', task, '--config', str(path)],
                       cwd=ROOT, text=True, capture_output=True)
    (REC / (label + '.json')).write_text(p.stdout)
    (REC / (label + '.err')).write_text(p.stderr)
    if p.returncode:
        raise RuntimeError(label + ': ' + p.stderr + p.stdout)
    return json.loads(p.stdout)


def prepare():
    REC.mkdir(parents=True, exist_ok=True)
    with (REC / 'selected-geometries.csv').open(encoding='utf-8-sig', newline='') as stream:
        geometries = list(csv.DictReader(stream))
    original = load(EXP / 'records/tasks-20261103/performance-scope.json')
    old_sizes = {r['N'] for r in original['geometries']}
    sizes = {int(r['N']) for r in geometries}
    assert len(geometries) == len(sizes) == 125
    assert old_sizes <= sizes and len(sizes - old_sizes) == 100
    cases = []
    for row in sorted(geometries, key=lambda r: int(r['N'])):
        n, l, r = map(int, [row['N'], row['L'], row['R']])
        assert n == 2 * l * r and 65536 <= n <= 2**24
        remaining = n
        for prime in [2, 3, 5, 7, 11, 13, 17]:
            while remaining % prime == 0:
                remaining //= prime
        assert remaining == 1
        for func in ['z2d_1d', 'd2z_1d']:
            cases.append(dict(N=n, func=func, L=l, R=r,
                merge_tr=row['merge_tr'] == 'True', merge_rt=row['merge_rt'] == 'True',
                recursive_first=row['recursive_first'] == 'True', mode='trtrt',
                structure=row['family']))
    assert len(cases) == len({(c['N'], c['func']) for c in cases}) == 250
    smoke = [next(c for c in cases if c['N'] not in old_sizes and c['structure'] == family and c['func'] == func)
             for family, func in [('TRTRT-TR0-RT0', 'z2d_1d'), ('TRTRT-TR1-RT1', 'd2z_1d')]]
    validation = load(CONFIG / 'EXP-133-trtrt-real-validate-20261103.json')
    validation.pop('pending_build_validation')
    validation['resources'].pop('dependency')
    validation['run_id'] = PREFIX + '-validate-20261104'
    validation['acceptance'] = 'Strict numerical <1e-9 and actual fusion/native-geometry checks for all 125 sizes in both directions. First two new representative cases fail fast; finish and aggregate the rest.'
    settings = validation['validation']
    settings.update(N_count=125, cases=smoke + [c for c in cases if c not in smoke],
                    sample_N=sorted(sizes), regressions=[], scope=SCOPE)
    dependencies = load(Path(settings['dependency_manifest']))
    for item in dependencies['dependencies']:
        item['sha256'] = sha(Path(item['path']))
    manifest = REC / 'validation-dependencies.json'
    dump(manifest, dependencies)
    settings.update(dependency_manifest=str(manifest), dependency_manifest_sha256=sha(manifest))
    script = SCRIPTS / 'validate_trtrt_expanded.py'
    inputs = [Path(settings['plan_probe_source']), REC / 'selected-geometries.csv', manifest]
    validation['post_build_validation'] = dict(script=str(script), sha256=sha(script),
        inputs=[dict(path=str(p), sha256=sha(p)) for p in inputs])
    vp = CONFIG / (PREFIX + '-validate-20261104.json')
    dump(vp, validation)

    scope = dict(experiment='EXP-133', user_decision='Add 100 new sizes, keep the old 25, and retime all 125.',
        case_scope=SCOPE, N_count=125, old_N_count=25, new_N_count=100,
        sample_N=sorted(sizes), old_N=sorted(old_sizes), new_N=sorted(sizes - old_sizes),
        geometries=geometries, cases=[dict(N=c['N'], func=c['func']) for c in cases],
        versions=['EXP132', 'EXP133'], processes=500, formal_samples=15000,
        warmups=10, event_iterations=30, selection='See selection.json; chosen before any new timing.',
        native_plan_policy='Actual dispatch must match the registered native geometry and tuning; no forced plan.',
        prior_data_policy='Original 25-size evidence unchanged; no historical times mixed into this run.')
    dump(REC / 'performance-scope.json', scope)
    measurement = load(CONFIG / 'EXP-133-trtrt-real-performance-20261103.json')
    measurement['run_id'] = PREFIX + '-performance-20261104'
    measurement['cases'] = scope['cases']
    measurement['case_scope'] = SCOPE
    measurement['coverage_path'] = str(REC / 'performance-scope.json')
    measurement['coverage_sha256'] = sha(REC / 'performance-scope.json')
    built = load(Path(validation['existing_build_validation']['build_record']))
    assert built['complete']
    measurement['arms']['candidate'] = copy.deepcopy(built['arm'])
    measurement['acceptance'] = 'After fresh numerical and actual-path validation, retime all 125 sizes and both versions with the unchanged 10/30 protocol. Keep all slow points; median ratios and IQRs only.'
    mp = CONFIG / (PREFIX + '-performance-20261104.json')
    dump(mp, measurement)
    plans = dict(validation=preview('validate', vp, 'validation-preview'),
                 performance=preview('measure', mp, 'performance-preview'))
    assert plans['performance']['processes'] == 500 and plans['performance']['event_iterations'] == 30
    free = shutil.disk_usage(ROOT).free
    assert free >= 20 * 1024**3
    dump(REC / 'preparation.json', dict(complete=True, N_count=125, new_N_count=100, cases=250,
        formal_processes=500, formal_samples=15000, smoke=smoke,
        library_sha256={a: plans['performance']['resolved_preregistration']['arms'][a]['library_sha256']
                        for a in ['previous', 'candidate']},
        storage=dict(free_bytes=free, artifact_peak_budget_bytes=20 * 1024**3,
            basis='Sequential validation/timing; at most one N-point numerical working set per process. Allow 20 GiB for retained RTC/trace/raw evidence; inspect actual usage on completion.'),
        rebuild=False, source_freeze=False, plotting='Two Chinese log-N scatter plots, all 30 samples/version, medians/IQR, same prior display style.'))
    print(json.dumps(dict(complete=True, sizes=125, new_sizes=100, cases=250, processes=500,
                          event_samples=15000, validation_config=str(vp), measurement_config=str(mp))))


def queue(job):
    vp = EXP / 'runs' / (PREFIX + '-validate-20261104') / 'submit-manifest.json'
    receipt = load(vp.with_name('submission.json'))
    assert receipt['job'].split(';')[0] == job
    mp = CONFIG / (PREFIX + '-performance-20261104.json')
    measurement = load(mp)
    queued = dict(schema_version=1, experiment='EXP-133', run_id=PREFIX + '-queue-20261104',
        gpu_arch='gfx936', resources=dict(measurement['resources'], dependency='afterok:' + job),
        revalidated_measurement=dict(validation_arm='candidate', validation_config=str(vp),
            validation_job_id=job, measurement_config=str(mp), measurement_config_sha256=sha(mp)))
    qp = CONFIG / (PREFIX + '-queue-20261104.json')
    dump(qp, queued)
    plan = preview('measure', qp, 'queue-preview')
    assert plan['processes'] == 500 and plan['event_samples'] == 15000
    print(json.dumps(dict(complete=True, queue_config=str(qp), dependency='afterok:' + job,
                          processes=plan['processes'], event_samples=plan['event_samples'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'queue'])
    parser.add_argument('--validation-job')
    args = parser.parse_args()
    prepare() if args.phase == 'prepare' else queue(args.validation_job)
