"""Validate EXP135's actual TRTRT last exchange and first FFT batch folding."""
import argparse
import datetime
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'experiments/EXP-133/scripts'))
import validate_trtrt_expanded as trtrt
from gate_validation_support import CaseError, write
from tools.workspace_manager import manager as mgr
from tools.workspace_manager.validation_finish import finish

PROFILE = 'exp135-trtrt-last-exchange-numerical-path'
INTERLEAVED = '_interleaved_last_pass_trtrt_real_v1_role10'


def first_fft(plan, case):
    outer = next(node for node in trtrt.walk(trtrt.plan_nodes(plan))
                 if node['scheme'] == 'CS_L1D_TRTRT'
                 and node['length'] == [case['N']//2])
    return outer['children'][0 if case['merge_tr'] else 1]


def fft_layout(node):
    layout = {key: node[key] for key in ('scheme', 'length', 'batch')}
    for field in ('iStrides', 'oStrides', 'iDist', 'oDist'):
        match = re.search(r'^\s*'+field+r':\s*(\d+(?: +\d+)*) *$', node['text'], re.M)
        mgr.require(match is not None, 'missing first FFT '+field)
        layout[field] = list(map(int, match[1].split()))
    return layout


def check_path(case, names, plan, reference_plan):
    expected = case['expectation']
    interleaved = [name for name in names if INTERLEAVED in name]
    mgr.require(interleaved == (names[-1:] if expected == 'interleaved_last_pass' else []),
                'actual last FFT did not match the registered exchange path')
    evidence = dict(expectation=expected, interleaved_last_pass=bool(interleaved))
    if case['mode'] != 'trtrt' or case['func'] != 'd2z_1d':
        return evidence

    actual = fft_layout(first_fft(plan, case))
    previous = fft_layout(first_fft(reference_plan, case))
    if expected == 'folded_first_stockham':
        l, r = case['L'], case['R']
        m = l*r
        mgr.require(previous == dict(scheme='CS_KERNEL_STOCKHAM', length=[l, r], batch=[1],
                                     iStrides=[1, l], oStrides=[1, l], iDist=[m], oDist=[m+1]),
                    'EXP133 reference does not show the original two-dimensional first FFT')
        mgr.require(actual == dict(scheme='CS_KERNEL_STOCKHAM', length=[l], batch=[r],
                                   iStrides=[1], oStrides=[1], iDist=[l], oDist=[l]),
                    'first FFT did not fold the packed rows into batches')
        launch = names[1]
        dim = re.search(r'_dim_(\d+)_', launch)
        mgr.require(launch.startswith(f'fft_rtc_fwd_len_{l}_')
                    and (dim is None or dim[1] == '1') and '_trtrt_real_' not in launch,
                    'actual first FFT launch was not the expected Stockham kernel')
        evidence['first_fft_launch'] = launch
    else:
        mgr.require(actual == previous, 'first FFT layout changed on a control path')
    evidence.update(first_fft=actual, reference_first_fft=previous)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('config', 'build-record', 'run', 'build', 'cache'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    settings = mgr.load(args.config)['validation']
    mgr.require(settings['profile'] == PROFILE, 'wrong validation profile')
    trtrt.check_dependencies(settings)

    matrix_file = mgr.inside(settings['matrix'])
    mgr.require(mgr.common.sha(matrix_file) == settings['matrix_sha256'], 'validation matrix differs')
    matrix = json.loads(matrix_file.read_text())
    case_map = {(c['N'], c['func']): c for c in matrix['cases']}
    smoke = [(c['N'], c['func']) for c in matrix['smoke']]
    mgr.require(len(case_map) == len(matrix['cases']) == settings['case_count']
                and len(set(smoke)) == len(smoke) == 2 and all(key in case_map for key in smoke),
                'invalid or duplicate validation cases')
    cases = [case_map[key] for key in smoke] + [case for key, case in case_map.items() if key not in smoke]

    built = json.loads(args.build_record.read_text())
    arm = built['arm']
    mgr.require(built['complete'] and built['job_id'] == settings['build_job_id']
                and all(arm[key] == settings[key] for key in ('source_commit', 'library_sha256')),
                'wrong EXP135 build identity')
    binary, identity = (mgr.inside(settings[key]) for key in ('binary', 'identity_binary'))
    for key, path in [('binary', binary), ('identity_binary', identity)]:
        mgr.require(mgr.common.sha(path) == settings[key+'_sha256'], 'validation helper differs: '+key)
    env, library = trtrt.library_environment(mgr.environment(args.cache), arm)
    env['FFT_TEST_ITERS'] = '30'
    gpu = json.loads(subprocess.check_output([str(identity)], env=env, text=True))
    mgr.require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == 'gfx936', 'single gfx936 required')
    folder = args.run/'trtrt-real-validation'
    folder.mkdir()
    loaded = subprocess.check_output(['ldd', str(binary)], env=env, text=True)
    (folder/'ldd.txt').write_text(loaded)
    libraries = [Path(line.split('=>')[-1].split()[0]).resolve()
                 for line in loaded.splitlines() if 'librocfft.so' in line]
    mgr.require(libraries and all(p == library.resolve() for p in libraries), 'wrong candidate library load')

    started = time.monotonic()
    record = dict(complete=False, formal=False, profile=PROFILE, gpu=gpu,
                  source_commit=arm['source_commit'], library_sha256=arm['library_sha256'],
                  reference_source_commit=settings['reference_source_commit'],
                  reference_library_sha256=settings['reference_library_sha256'],
                  matrix_sha256=settings['matrix_sha256'], numerical=[], dispatch=[], failures=[],
                  start=datetime.datetime.now(datetime.timezone.utc).isoformat())

    def save():
        record['elapsed_seconds'] = time.monotonic()-started
        write(args.run/'trtrt-real-validation.json', record)

    try:
        for index, case in enumerate(cases):
            n, func = case['N'], case['func']
            try:
                case_folder = folder/f'{n}-{func}'
                ref = (mgr.inside(case['baseline_plan']).read_text()
                       if case['mode'] == 'trtrt' else None)
                numerical, dispatch = trtrt.trace_case(binary, case, env, case_folder, ref)
                record['numerical'].append(numerical)
                try:
                    plan = (case_folder/'metadata/plan.txt').read_text()
                    dispatch['exp135'] = check_path(case, dispatch['actual_names'], plan, ref)
                except ValueError as error:
                    raise CaseError('actual EXP135 dispatch', str(error)) from error
                record['dispatch'].append(dispatch)
                print('TRTRT_CHECK_PASS', n, func, flush=True)
            except Exception as error:
                record['failures'].append(dict(N=n, func=func, stage=getattr(error, 'stage', 'case'),
                    error=type(error).__name__, message=str(error),
                    returncode=getattr(error, 'returncode', None) or 1))
                print('TRTRT_CHECK_FAIL', n, func, str(error), flush=True)
                if index < len(smoke):
                    raise RuntimeError('representative TRTRT smoke failed') from error
            save()
        mgr.require(not record['failures'] and len(record['dispatch']) == len(cases),
                    'independent validation failures: '+str(record['failures']))
        finish(record, built, gpu, env, library, identity)
    except Exception as error:
        record['failure'] = dict(error=type(error).__name__, message=str(error))
        raise
    finally:
        save()
    print(json.dumps(dict(complete=True, cases=len(cases), elapsed_seconds=record['elapsed_seconds'])))


if __name__ == '__main__':
    main()
