"""Capture native EXP137 code objects from additional FFT plans."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import traceback

ROOT = Path('/public/home/zhangkewei/zr')
sys.path[:0] = [str(ROOT / p) for p in ('tools/fft_measurement',
    'experiments/EXP-137/records/sbrr-inline-20261117/r3')]

from diagnose_sbrr_inline import dump, run, mgr
import cufft261012_contract as contract


def check_file(item):
    p = mgr.inside(item['path'])
    if hashlib.sha256(p.read_bytes()).hexdigest() != item['sha256']:
        raise ValueError(f'Wrong build artifact: {p}')
    return p


def capture(folder, args, env):
    cache = folder / 'native.db'
    settings = dict(env, FFT_TEST_OUT=str(folder), ROCFFT_RTC_CACHE_PATH=str(cache), ROCFFT_LAYER='40',
                    ROCFFT_LOG_PLAN_PATH=str(folder / 'plan.txt'), ROCFFT_LOG_RTC_PATH=str(folder / 'rtc.txt'))
    run(args, settings, folder / 'capture.log', timeout=85)
    plan = (folder / 'plan.txt').read_text()
    schemes = sorted(set(re.findall(r'^\s*scheme:\s*(\S+)$', plan, re.M)))
    if not schemes or not cache.is_file():
        raise ValueError(f'Missing plan and RTC cache: {folder}')
    with closing(sqlite3.connect(cache.as_uri() + '?mode=ro&immutable=1', uri=True)) as connection:
        names = [name for name, in connection.execute('SELECT kernel_name FROM cache_v1 ORDER BY kernel_name')]
    if not names:
        raise ValueError(f'Empty RTC cache: {cache}')
    return dict(cache=str(cache.relative_to(ROOT)), schemes=schemes, kernels=names)


def capture_1d(folder, binary, case, env):
    n = case['N']
    func = case['func']
    result = capture(folder, [binary, n, 1, func], env)
    rows = contract.read_rows(folder / 'fft_test_1d.csv')
    samples = contract.read_samples(folder / 'fft_test_1d.samples.csv')
    numerical = contract.read_check(folder / 'fft_test_1d.check.csv')
    if len(rows) != 1 or max(abs(float(numerical[k])) for k in ('err_a', 'err_b')) >= 1e-9:
        raise ValueError(f'Numerical check failed: {folder}')
    contract.validate_process(rows[0], samples, numerical, n, func, 30)
    result.update(numerical=numerical)
    return result


def capture_nd(folder, bench, case, env):
    return capture(folder, [bench, '--length', *case['length'], '--precision', 'double', '--notInPlace',
                       '--transformType', case['type'], '--ntrial', 1], env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'run', 'build', 'cache'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    cfg = mgr.load(args.config)
    arm = cfg['arms']['candidate']
    study = cfg['device_call_audit']
    lib = check_file(dict(path=str(Path(arm['install'])/'lib/librocfft.so.0.1'), sha256=arm['library_sha256']))
    binary, identity, bench = [check_file(study[key]) for key in ('binary', 'identity', 'bench')]
    out = args.run.resolve() / 'device-call-audit'
    out.mkdir()
    env = mgr.environment(args.cache)
    for key in ('ROCFFT_RTC_CACHE_READ_DISABLE', 'ROCFFT_RTC_CACHE_WRITE_DISABLE'):
        env.pop(key, None)
    env.update(LD_PRELOAD=str(lib), LD_LIBRARY_PATH=str(lib.parent) + ':' + env['LD_LIBRARY_PATH'],
               FFT_TEST_ITERS='30', ROCFFT_RTC_SYS_CACHE_PATH=str(out/'empty-system-cache.db'))
    gpu = json.loads(run([identity], env, out/'gpu.json'))
    if gpu['count'] != 1 or gpu['arch'].split(':')[0] != 'gfx936':
        raise ValueError('Expected one gfx936 device')
    result = dict(complete=False, job_id=env['SLURM_JOB_ID'], source_commit=arm['source_commit'],
                  gpu=gpu, cases=[])
    for probe in [*cfg['cases'], *study['nd_probes']]:
        tag = f"{probe['func']}-{probe['N']}" if 'N' in probe else (
            '-'.join(map(str, probe['length'])) + f"-type-{probe['type']}")
        try:
            case = (capture_1d(out/tag, binary, probe, env) if 'N' in probe else capture_nd(out/tag, bench, probe, env))
            result['cases'].append(dict(probe, **case, status='captured'))
            print(f'{tag} captured {len(case["kernels"])} objects {case["schemes"]}', flush=True)
        except Exception as exc:
            traceback.print_exc()
            result['cases'].append(dict(probe, status='failed', error=repr(exc)))
        dump(out/'captures.json', result)
    result['complete'] = all(case['status']=='captured' for case in result['cases'])
    dump(out/'captures.json', result)
    if not result['complete']:
        raise RuntimeError('Some captures failed. See captures.json')


if __name__ == '__main__':
    main()
