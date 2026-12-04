from pathlib import Path
import csv
import hashlib
import json
import subprocess

ROOT = Path('/public/home/zhangkewei/zr')
REC = ROOT / 'experiments/EXP-133/records/tasks-20261103'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    config = json.loads((REC/'validation-config-skeleton.json').read_text())
    with (REC/'static-geometries.csv').open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    cases = []
    for row in rows:
        family = row['historical_family']
        recursive = 'recursive' in family
        for func in ['z2d_1d', 'd2z_1d']:
            cases.append(dict(
                N=int(row['N']), func=func, L=int(row['first_fft']), R=int(row['last_fft']),
                merge_tr=False if recursive else 'TR1-' in family,
                merge_rt=int(row['old_last_rows_per_block']) >= 4 if recursive else family.endswith('RT1'),
                recursive_first=recursive, mode='trtrt', structure=family))
    smoke = [next(c for c in cases if c['N'] == 69972 and c['func'] == 'z2d_1d'),
             next(c for c in cases if c['N'] == 65824 and c['func'] == 'd2z_1d')]
    cases = smoke + [c for c in cases if c not in smoke]
    assert len(cases) == 50 and len({(c['N'], c['func']) for c in cases}) == 50
    binary_dir = ROOT/'experiments/EXP-131/artifacts/build/measurement/EXP-131-official-full-performance-20261101'
    probe = ROOT/'experiments/EXP-133/scripts/trtrt_plan_probe.cpp'
    regressions = [dict(N=65536, func=f, mode='cc') for f in ['z2d_1d', 'd2z_1d']]
    regressions.append(dict(N=150, func='z2z_1d', mode='ordinary'))
    config['validation'] = dict(
        profile='exp133-trtrt-real-numerical-path', cases=cases,
        sample_N=sorted({c['N'] for c in cases}), regressions=regressions,
        binary=str(binary_dir/'fft_test_1d'), binary_sha256=sha(binary_dir/'fft_test_1d'),
        identity_binary=str(binary_dir/'device_identity'), identity_binary_sha256=sha(binary_dir/'device_identity'),
        plan_probe_source=str(probe), plan_probe_source_sha256=sha(probe),
        reference_build_record=str(ROOT/'experiments/EXP-132/runs/EXP-132-register-exchange-build-20261102/build-provenance.json'),
        reference_source_commit='25d77144101d94a09d567a8ee8568f3f864b960f',
        reference_library_sha256='74f988849848568abf2f335d1e48217e1e7371edb037b9f01d30fa9ff23de8d2',
        scope='25 default TRTRT N, five structural classes, both directions; three shared-interface regressions. Compare actual EXP132 geometry via one untimed execution per case. No forced decomposition or load path.')
    script = ROOT/'experiments/EXP-133/scripts/validate_trtrt.py'
    dependencies = [ROOT/'experiments/EXP-129/scripts/gate_validation_support.py',
                    ROOT/'experiments/EXP-129/scripts/cc_dispatch.py',
                    ROOT/'experiments/EXP-131/scripts/validate_radix_arithmetic.py',
                    ROOT/'tools/workspace_manager/validation_finish.py']
    manifest = REC/'validation-dependencies.json'
    manifest.write_text(json.dumps(dict(dependencies=[dict(path=str(p), sha256=sha(p)) for p in dependencies]),
                                   indent=2)+'\n')
    config['validation']['dependency_manifest'] = str(manifest)
    config['validation']['dependency_manifest_sha256'] = sha(manifest)
    inputs = [probe, REC/'static-geometries.csv', manifest]
    for path in inputs:
        assert path.exists(), path
    config['post_build_validation'] = dict(script=str(script), sha256=sha(script),
        inputs=[dict(path=str(path), sha256=sha(path)) for path in inputs])
    path = ROOT/'configs/experiments/EXP-133-trtrt-real-validate-20261103.json'
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n')
    (REC/'validation-scope.json').write_text(json.dumps(dict(cases=cases, regressions=regressions,
        smoke=smoke, acceptance=config['acceptance']), ensure_ascii=False, indent=2)+'\n')
    process = subprocess.run(['python3', 'manage.py', 'validate', '--config', str(path)],
                             cwd=ROOT, capture_output=True, text=True)
    (REC/'validation-preview.json').write_text(process.stdout)
    (REC/'validation-preview.err').write_text(process.stderr)
    print(process.stdout)
    print(process.stderr)
    raise SystemExit(process.returncode)


if __name__ == '__main__':
    main()
