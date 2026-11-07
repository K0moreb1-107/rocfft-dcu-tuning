"""Register a small independent validation of the retained EXP134 build."""
from pathlib import Path
import json
import subprocess

from audit_trtrt_coverage import ROOT, EXP, REC, BUILD, VAL, load, sha, dump

BASE = ROOT/'configs/experiments/EXP-134-trtrt-125-validate-20261106.json'
RUN_ID = 'EXP-134-trtrt-coverage-validate-20261107'
CONFIG = ROOT/'configs/experiments'/f'{RUN_ID}.json'


def main():
    census = load(REC/'coverage-estimate.json')
    selected = load(REC/'selected-cases.json')
    assert selected == census['selected'] and len(selected) == 11
    config = load(BASE)
    settings = config['validation']
    previous = {x['N'] for x in load(VAL)['dispatch']}
    new = sorted({x['N'] for x in selected})
    assert len(new) == 11 and not previous.intersection(new)
    manifest = REC/'selected-cases.json'
    cases = [dict(row, func=func, mode='trtrt') for row in selected
             for func in ('z2d_1d', 'd2z_1d')]
    smoke_keys = [(66560, 'z2d_1d'), (14198570, 'd2z_1d')]
    smoke = [next(c for c in cases if (c['N'],c['func'])==key) for key in smoke_keys]
    settings.update(cases=smoke+[c for c in cases if c not in smoke],
                    sample_N=new, N_count=len(new), regressions=[],
                    scope='11 previously untested default TRTRT sizes, both directions. Cover missing block row counts, recursive CC without outer RT and exact inclusive upper limit. Reuse EXP134 build and EXP133 reference.')
    config['run_id'] = RUN_ID
    config['resources']['time_limit'] = '00:30:00'
    config['resources'].pop('dependency', None)
    config.pop('pending_build_validation', None)
    config['acceptance'] = 'Numerical error <1e-9 and actual v4 roles 8/9/10, preserving default geometry and original tuning; two representative cases fail fast, then aggregate remaining errors. No performance job.'
    hook = config['post_build_validation']
    hook['inputs'] = [entry for entry in hook['inputs'] if not entry['path'].endswith('selected-geometries.csv')]
    hook['inputs'].append(dict(path=str(manifest),sha256=sha(manifest)))
    assert sha(Path(hook['script'])) == hook['sha256']
    assert all(sha(Path(entry['path'])) == entry['sha256'] for entry in hook['inputs'])
    assert Path(config['existing_build_validation']['build_record']) == BUILD
    assert load(BUILD)['arm']['library_sha256'] == census['library_sha256']
    for key in ('binary','identity_binary','plan_probe_source','dependency_manifest'):
        assert sha(Path(settings[key])) == settings[key+'_sha256'], key
    assert not (EXP/'runs'/RUN_ID).exists(), 'Already submitted; use existing receipt'
    dump(CONFIG, config)
    command = ['python3','manage.py','validate','--config',str(CONFIG)]
    preview = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    (REC/'validation-preview.json').write_text(preview.stdout)
    (REC/'validation-preview.err').write_text(preview.stderr)
    if preview.returncode:
        raise RuntimeError(preview.stderr+preview.stdout)
    d = json.loads(preview.stdout)
    assert d['task']=='validate' and d['existing_build'] and not d['rebuild_required']
    assert d['library_sha256']==census['library_sha256']
    assert '--exclusive' in d['submission_command']
    dump(REC/'preflight.json',dict(complete=True,config=str(CONFIG),config_sha256=sha(CONFIG),
          N_count=len(new),directions=2,validation_cases=len(cases),smoke=smoke_keys,
          same_existing_build=True,reference='EXP133 retained build',
          validation_only=True,preview_command=command,library_sha256=d['library_sha256']))
    print(json.dumps(dict(config=str(CONFIG),cases=len(cases),sizes=new,preview=d),indent=2))


if __name__ == '__main__':
    main()
