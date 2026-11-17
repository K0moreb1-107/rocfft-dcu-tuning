"""Register the RTC-only SBRR experiment with the managed diagnostic task."""
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path('/public/home/zhangkewei/zr')
EXP = ROOT / 'experiments/EXP-137'
RECORD = EXP / 'records/sbrr-inline-20261117'
RUN_ID = 'EXP-137-sbrr-inline-diagnose-20261117'
PREVIOUS_RUN = EXP / 'runs/EXP-137-smooth100-performance-20261116'
BRANCH = 'exp-137-cc-odd-inverse-rows'


def load(path):
    assert path.resolve().is_relative_to(ROOT)
    return json.loads(path.read_bytes())


def sha(path):
    assert path.resolve().is_relative_to(ROOT)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def git(*args, env=None, data=None):
    return subprocess.run(['git', '-c', 'status.showUntrackedFiles=no',
        '-c', 'submodule.recurse=false', *args], cwd=ROOT, text=True, env=env, input=data,
        stdout=subprocess.PIPE, check=True, timeout=60).stdout.strip()


def commit_inputs(paths):
    # Build the new tree from HEAD plus the explicit diagnostic inputs. The
    # shared workspace's large tracked tree makes partial-commit status very slow.
    head = git('rev-parse', 'HEAD')
    git('add', '--', *paths)
    folder = EXP / 'artifacts/preflight/sbrr-inline-20261117'
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / 'index'))
        git('read-tree', head, env=env)
        git('add', '--', *paths, env=env)
        tree = git('write-tree', env=env)
    if tree == git('rev-parse', head + '^{tree}'):
        return head
    commit = git('commit-tree', tree, '-p', head, data='EXP137 register isolated SBRR inlining diagnostic\n')
    git('update-ref', 'refs/heads/' + BRANCH, commit, head)
    print('tool_source_commit', commit, flush=True)
    return commit


def main():
    assert git('branch', '--show-current') == BRANCH
    matrix = RECORD / 'matrix.json'
    script = RECORD / 'diagnose_sbrr_inline.py'
    cases = load(matrix)['selected']
    assert len(cases) == 48
    previous_manifest = load(PREVIOUS_RUN / 'submit-manifest.json')
    prior = load(PREVIOUS_RUN / 'provenance.json')
    built = load(EXP / 'runs/EXP-137-pow2-cc-fallback-build-20261114/build-provenance.json')
    build_folder = EXP / 'artifacts/build/measurement/EXP-137-smooth100-performance-20261116'
    binary, identity = (build_folder / name for name in ['fft_test_1d', 'device_identity'])
    helper = Path(built['plan']['paths']['build']) / 'library/src/rocfft_rtc_helper'
    assert prior['complete'] and prior['arms']['candidate']['source_commit'] == built['arm']['source_commit']
    assert prior['arms']['candidate']['library_sha256'] == built['arm']['library_sha256']
    assert prior['arms']['candidate']['binary_sha256'] == sha(binary)
    assert prior['identity_binary_sha256'] == sha(identity)
    inputs = [RECORD/'select_cases.py', RECORD/'prepare_diagnostic.py', matrix,
              *(ROOT / p for p in [
                  'experiments/EXP-129/scripts/cc_dispatch.py',
                  'manage.py', 'jobs/workspace_task.slurm',
                  'tools/workspace_manager/manager.py', 'tools/workspace_manager/diagnostics.py',
                  'tools/fft_measurement/cufft261012_contract.py',
                  'tools/fft_measurement/common.py', 'tools/fft_measurement/sample_contract.py'])]
    paths = [str(x.relative_to(ROOT)) for x in (script, *[p for p in inputs if p.is_relative_to(RECORD)])]
    commit = commit_inputs(paths)
    cfg = {k: previous_manifest[k] for k in ('schema_version', 'policy', 'timing_source_sha256',
        'timing_support_sha256', 'timing_warmups', 'event_iterations', 'gpu_arch', 'experiment',
        'candidate_branch', 'a100_reference')}
    # Existing arm identities are required by the managed entry point. Both
    # executions below use the verified candidate library with paired RTC caches.
    cfg.update(run_id=RUN_ID, resources=dict(partition='hx1hdnormal01', cpus=8,
        time_limit='01:30:00', node_exclusive=True, exclude='a01r4n05'),
        cases=[dict(N=c['N'], func='z2z_1d') for c in cases],
        arms={k: previous_manifest['arms'][k] for k in ('previous', 'candidate')},
        case_scope='48 default-z2z TRTRT candidates, selected without timing by size and R footprint. Keep only real T-SBRR-T-SBRR-T plans.',
        comparison_kind='EXP137_RTC_sbrr_inline_diagnostic',
        comparison_description='One EXP137 library and two local RTC caches, with an inline attribute changed only on R-taking functions in the two executed SBRRs.',
        acceptance='Require the same default TRTRT plan and actual launch geometry. Strict numeric check before profiling the inline cache. Retain both alternating-order traces and code-object evidence.',
        sbrr_inline_study=dict(matrix=str(matrix), matrix_sha256=sha(matrix),
            **{name: dict(path=str(p), sha256=sha(p)) for name, p in
               [('binary', binary), ('identity', identity), ('rtc_helper', helper)]}))
    cfg['diagnostic'] = dict(script=str(script), sha256=sha(script),
        tool_source_commit=commit, reason='Test whether SBRR device calls and scratch account for slow non-fused TRTRT stages.',
        inputs=[dict(path=str(p), sha256=sha(p)) for p in inputs])
    config = ROOT / 'configs/experiments' / (RUN_ID + '.json')
    dump(config, cfg)
    preview = subprocess.run(['python3', 'manage.py', 'diagnose', '--config', str(config)], cwd=ROOT,
                             text=True, capture_output=True, timeout=60)
    (RECORD / 'preview.json').write_text(preview.stdout)
    (RECORD / 'preview.stderr').write_text(preview.stderr)
    if preview.returncode:
        raise RuntimeError(preview.stderr)
    plan = json.loads(preview.stdout)
    print(json.dumps(dict(config=str(config), cases=plan['cases'], command=plan['submission_command'],
                          candidate=cfg['arms']['candidate']['source_commit']), indent=2))


if __name__ == '__main__':
    main()
