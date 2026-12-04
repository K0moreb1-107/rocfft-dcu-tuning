"""Register the fixed EXP140 RTC-only diagnostics and their baseline inputs."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from make_matrix import FORMS, ordered_parents, read, BUILD


ROOT = Path('/public/home/zhangkewei/zr')
EXP = ROOT/'experiments/EXP-140'
SCRIPTS = EXP/'scripts'
RECORD = EXP/'records/sbrr-inline'
BRANCH = 'exp-140-sbrr-inline'
PARENT = 'eac978a2'
BASELINE = '69e23122271946d9d572801153c0ce444d8a20e9'
REFERENCE_RUN = ROOT/'experiments/EXP-139/runs/EXP-139-cc-precision-performance-built-20261119'
REFERENCE_BIN = ROOT/'experiments/EXP-139/artifacts/build/measurement'/REFERENCE_RUN.name
DAY = '20261119'
CONFIG_DIR = ROOT/'configs/experiments'
TOOLS = ('manage.py', 'jobs/workspace_task.slurm', 'tools/workspace_manager/manager.py',
         'tools/workspace_manager/diagnostics.py', 'tools/fft_measurement/cufft261012_contract.py',
         'tools/fft_measurement/common.py', 'tools/fft_measurement/sample_contract.py',
         'experiments/EXP-129/scripts/cc_dispatch.py',
         'experiments/EXP-137/records/sbrr-inline-20261117/r3/diagnose_sbrr_inline.py',
         'experiments/EXP-137/records/sbrr-inline-20261117/r3/inspect_rtc.py',
         'experiments/EXP-137/records/device-call-audit-20261117/audit_device_calls.py')


def digest(path):
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError(f'Input is outside zr: {path}')
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def entry(path):
    return dict(path=str(path), sha256=digest(path))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def git(*args, env=None, data=None):
    return subprocess.run(['git', '-c', 'status.showUntrackedFiles=no', '-c', 'submodule.recurse=false', *args],
                          cwd=ROOT, text=True, env=env, input=data, stdout=subprocess.PIPE, check=True,
                          timeout=70).stdout.strip()


def open_branch():
    if git('branch', '--show-current') == BRANCH:
        git('merge-base', '--is-ancestor', PARENT, 'HEAD')
        return
    if git('branch', '--show-current') != 'exp-139-cc-precision' or git('rev-parse', '--short=8', 'HEAD') != PARENT:
        raise ValueError('Checked-out EXP139 source changed')
    src = 'rocm-libraries-rocm-7.2.2/projects/rocfft'
    if git('diff', '--name-only', 'HEAD', '--', src):
        raise ValueError('rocFFT source has local changes')
    git('merge-base', '--is-ancestor', 'main', PARENT)
    # EXP139 is already a descendant of main. Point the new branch at that
    # verified ancestor chain without checking out an intermediate source tree.
    git('switch', '-c', BRANCH, PARENT)
    print('branch', BRANCH, git('rev-parse', 'HEAD'), flush=True)


def commit_inputs(files, message):
    if git('branch', '--show-current') != BRANCH:
        raise ValueError('Expected EXP140 checked out')
    paths = [str(f.relative_to(ROOT)) for f in files]
    head = git('rev-parse', 'HEAD')
    temporary = EXP/'artifacts/preflight'
    temporary.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary) as folder:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(folder)/'index'))
        git('read-tree', head, env=env)
        git('add', '--', *paths, env=env)
        tree = git('write-tree', env=env)
    if tree == git('rev-parse', head+'^{tree}'):
        return head
    git('add', '--', *paths)
    commit = git('commit-tree', tree, '-p', head, data=message+'\n')
    git('update-ref', 'refs/heads/'+BRANCH, commit, head)
    return commit


def run_name(stage):
    return f'EXP-140-sbrr-inline-{stage}-{DAY}'


def run_path(stage):
    return EXP/'runs'/run_name(stage)


def receipt(stage):
    return str(read(run_path(stage)/'submission.json')['job']).split(';')[0]


def measure_common():
    manifest = read(REFERENCE_RUN/'submit-manifest.json')
    return {k:manifest[k] for k in ('schema_version', 'policy', 'timing_source_sha256',
            'timing_support_sha256', 'timing_warmups', 'event_iterations', 'gpu_arch', 'a100_reference')}


def submit(stage, task, config, execute):
    path = CONFIG_DIR/(run_name(stage)+'.json')
    if (run_path(stage)/'submission.json').is_file():
        print('existing', stage, receipt(stage), flush=True)
        return receipt(stage)
    if run_path(stage).exists():
        raise ValueError(f'A submission reservation already exists without a job receipt: {run_path(stage)}')
    save(path, config)
    command = [sys.executable, 'manage.py', task, '--config', str(path)]
    preview = subprocess.run(command, text=True, capture_output=True, check=False, timeout=80, cwd=ROOT)
    (RECORD/f'{stage}-preview.json').write_text(preview.stdout, encoding='utf-8')
    (RECORD/f'{stage}-preview.stderr').write_text(preview.stderr, encoding='utf-8')
    if preview.returncode:
        raise RuntimeError(preview.stderr)
    result = json.loads(preview.stdout)
    print('preview', stage, {k:v for k,v in result.items() if k in ('cases', 'processes', 'kernel_count')}, flush=True)
    if execute:
        subprocess.run(command+['--execute'], check=True, cwd=ROOT, timeout=100)
        return receipt(stage)


def main(execute):
    RECORD.mkdir(parents=True, exist_ok=True)
    open_branch()
    build = read(BUILD)
    timing = read(REFERENCE_RUN/'provenance.json')
    require_baseline = build['complete'] and timing['complete'] and build['arm']['source_commit'] == BASELINE
    if not require_baseline or timing['arms']['candidate']['library_sha256'] != build['arm']['library_sha256']:
        raise ValueError('Claimed baseline and the validated EXP139 installation differ')
    binary = REFERENCE_BIN/'fft_test_1d'
    identity = REFERENCE_BIN/'device_identity'
    if (digest(binary) != timing['arms']['candidate']['binary_sha256']
            or digest(identity) != timing['identity_binary_sha256']):
        raise ValueError('The frozen v3 harness identity differs')
    install = Path(build['arm']['install'])
    (helper,) = install.glob('lib/rocfft/*/rocfft_rtc_helper')
    matrix_path = RECORD/'screen-matrix.json'
    matrix = ordered_parents(build)
    counts = Counter(f for row in matrix['preferred'] for f in row['priority'])
    print('static shortlist', len(matrix['preferred']), dict(counts), flush=True)
    save(matrix_path, matrix)
    script = SCRIPTS/'sbrr_study.py'
    paths = [script, matrix_path, SCRIPTS/'make_matrix.py', SCRIPTS/'register_study.py']
    ledger = ROOT/'VKFFT_ROCFFT_OPTIMIZATION_DIRECTIONS.md'
    notebook = '## EXP-140 普通 SBRR 核心内联（2026-11-19）'
    content = ledger.read_text(encoding='utf-8')
    if notebook not in content:
        with ledger.open('a', encoding='utf-8') as stream:
            stream.write(f'\n{notebook}\n\n从 EXP139 eac978a2 继续，以构建 1166840 的 69e23122 为原版。'
                         '只按实际派发代码对象中指向 SBRR_device 的独立调用选取至多 300 个不同父长度，'
                         '保留每个合格方向。先对照原版、核心内联和三处内联，再决定最小改动。'
                         '配置、验证和结果保存在 `experiments/EXP-140/`。\n')
    commit = commit_inputs([*paths, ledger], 'EXP140 register SBRR inlining pilot and dispatch screening')
    print('diagnostic source', commit, flush=True)
    inputs = [matrix_path, *(ROOT/name for name in TOOLS)]
    manifest = read(REFERENCE_RUN/'submit-manifest.json')
    for mode in ('pilot', 'screen'):
        # A candidate arm is required by the diagnostic manifest schema. The
        # runner deliberately uses only the verified previous arm in both jobs.
        arms = dict(previous=build['arm'], candidate=manifest['arms']['previous'])
        cases = matrix['pilot'] if mode == 'pilot' else [dict(N=r['N'], func=f)
            for r in matrix['preferred'] for f in (FORMS if r['N'] % 2 == 0 else FORMS[:1])]
        resources = dict(partition='hx1hdnormal01', cpus=8, node_exclusive=True, exclude='a01r4n05',
                         time_limit='01:00:00' if mode == 'pilot' else '03:00:00')
        if mode == 'screen' and execute:
            resources['dependency'] = 'afterok:'+receipt('pilot')
        cfg = dict(measure_common(), experiment='EXP-140', candidate_branch=BRANCH, run_id=run_name(mode),
                   resources=resources, cases=cases, arms=arms,
                   case_scope='Default double precision batch-one EXP139 plans, up to 300 unique parents.',
                   comparison_kind='EXP140_SBRR_RTC_diagnostic',
                   acceptance='Require the actual native launch and a machine-code call to an SBRR device in screening.',
                   sbrr_inline_study=dict(mode=mode, binary=entry(binary), identity=entry(identity),
                                         helper=entry(helper), matrix=entry(matrix_path)),
                   diagnostic=dict(script=str(script), sha256=digest(script), inputs=[entry(p) for p in inputs],
                       tool_source_commit=commit, reason='Verify native calls and isolate SBRR-only force inlining.'))
        submit(mode, 'diagnose', cfg, execute)


if __name__ == '__main__':
    main('--execute' in sys.argv)
