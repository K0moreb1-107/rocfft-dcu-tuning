"""Compare ordinary-complex plans and kernels in EXP096, EXP129 and EXP131."""
import argparse
import datetime
import hashlib
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path('/public/home/zhangkewei/zr')
sys.path[:0] = [str(ROOT), str(ROOT/'tools/fft_measurement'),
                str(ROOT/'experiments/EXP-129/scripts'),
                str(ROOT/'experiments/EXP-131/scripts')]
from tools.workspace_manager import manager as mgr
from cc_dispatch import inspect_dispatch
import cufft261012_contract as contract
import validate_radix_arithmetic as arithmetic


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def run(command, env, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/(name+'.out')).open('wb') as out, (folder/(name+'.err')).open('wb') as err:
        subprocess.run([str(x) for x in command], env=env, cwd=ROOT,
                       stdout=out, stderr=err, check=True)


def numerical(folder, n):
    rows = contract.read_rows(folder/'fft_test_1d.csv')
    samples = contract.read_samples(folder/'fft_test_1d.samples.csv')
    check = contract.read_check(folder/'fft_test_1d.check.csv')
    if len(rows) != 1:
        raise ValueError('expected one process output')
    values = contract.validate_process(rows[0], samples, check, n, 'z2z_1d', 30)
    return dict(check=check, diagnostic_event_median_us=1000*statistics.median(values))


def stats(values):
    return dict(median=statistics.median(values), p25=contract.percentile(values, .25),
                p75=contract.percentile(values, .75), count=len(values))


def summarize_trace(plan, events):
    actual, dispatch = inspect_dispatch(plan, events, 'z2z_1d')
    timers = sorted((e for e in events if e.get('cat') == 'HIP'
                     and e['name'] == 'hipEventRecord'), key=lambda e: int(e['args']['index']))
    device = sorted((e for e in events if e.get('cat') == 'HIPOPS'),
                    key=lambda e: int(e['args']['index']))
    windows = [[e for e in device
                if int(start['args']['index']) < int(e['args']['index']) < int(stop['args']['index'])]
               for start, stop in zip(timers[20::2], timers[21::2])]
    if len(windows) != 30:
        raise ValueError('expected thirty instrumented windows')
    sums = [sum(float(e['dur']) for e in group) for group in windows]
    spans = [float(g[-1]['ts'])+float(g[-1]['dur'])-float(g[0]['ts']) for g in windows]
    return dict(dispatch=dispatch, kernel_names=[e['name'] for e in actual],
                plan_schemes=sorted(set(re.findall(r'\bCS_L1D_\w+', plan))),
                window_kernel_sum_us=stats(sums), window_device_span_us=stats(spans),
                window_gap_us=stats([span-total for span, total in zip(spans, sums)]),
                kernels=[dict(name=e['name'], stats_us=stats([float(g[i]['dur']) for g in windows]))
                         for i, e in enumerate(actual)],
                launch_geometry=re.findall(r'GridParams\n(.*?)End GridParams', plan, re.S)[-1].strip(),
                occupancy=re.findall(r'Kernel occupancy:\s*(\d+)', plan)[-len(actual):] or None)


def sources(text, names):
    blocks = arithmetic.kernel_blocks(text)
    result = []
    for name in names:
        captured = blocks.get(name, [])
        item = dict(kernel=name, rtc_source_available=bool(captured))
        if captured:
            if len(set(captured)) != 1:
                raise ValueError('ambiguous captured kernel source')
            body = captured[0]
            tokens = arithmetic.tokens(body)
            definitions = arithmetic.butterfly_definitions(tokens)
            calls = arithmetic.calls_outside_butterflies(tokens, definitions)
            item.update(sha256=hashlib.sha256(body.encode()).hexdigest(),
                        forward_calls={fn:count for fn,count in calls.items() if fn.startswith('Fwd')},
                        forward_body_sha256={fn:arithmetic.token_sha(definitions[fn]['body'])
                                             for fn in calls if fn.startswith('Fwd') and fn in definitions})
        result.append(item)
    return result


def profile(binary, n, env, folder):
    metadata, traced = folder/'metadata', folder/'profile'
    for part in [metadata/'harness', traced/'harness', traced/'data']:
        part.mkdir(parents=True)
    logged = dict(env, FFT_TEST_OUT=str(metadata/'harness'), ROCFFT_LAYER='40',
                  ROCFFT_LOG_PLAN_PATH=str(metadata/'plan.txt'),
                  ROCFFT_LOG_RTC_PATH=str(metadata/'rtc.txt'))
    run([binary, n, 1, 'z2z_1d'], logged, metadata, 'metadata')
    metadata_check = numerical(metadata/'harness', n)
    selected = dict(env, FFT_TEST_OUT=str(traced/'harness'))
    run([mgr.DTK+'/bin/hipprof', '--hip-trace', '--trace-args', '--output-type', '0',
         '-o', traced/'trace', '-d', traced/'data', binary, n, 1, 'z2z_1d'], selected, traced, 'trace')
    child = re.search(r'exited with status:\s*(\d+)', (traced/'trace.err').read_text())
    if child and int(child[1]) != 0:
        raise RuntimeError('profiled child returned '+child[1])
    profile_check = numerical(traced/'harness', n)
    plan = (metadata/'plan.txt').read_text()
    events = json.loads((traced/'trace.json').read_text())['traceEvents']
    result = summarize_trace(plan, events)
    rtc = (metadata/'rtc.txt').read_text() if (metadata/'rtc.txt').exists() else ''
    result.update(sources=sources(rtc, result['kernel_names']),
                  metadata_numerical=metadata_check, profile_numerical=profile_check)
    write(folder/'evidence.json', result)
    return result


def compare(before, after):
    same = before['kernel_names'] == after['kernel_names']
    result = dict(same_kernel_sequence=same, before_kernels=len(before['kernel_names']),
                  after_kernels=len(after['kernel_names']),
                  same_launch_geometry=before['launch_geometry'] == after['launch_geometry'])
    for key in ['window_kernel_sum_us', 'window_device_span_us', 'window_gap_us']:
        result[key] = dict(before=before[key], after=after[key])
    if same:
        result['per_kernel_ratio'] = [p['stats_us']['median']/q['stats_us']['median']
                                      for p,q in zip(before['kernels'], after['kernels'])]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['config', 'run', 'build', 'cache']:
        parser.add_argument('--'+key, type=Path, required=True)
    a = parser.parse_args()
    cfg = mgr.load(a.config)
    settings = cfg['z2z_reason']
    binary = mgr.inside(settings['binary'])
    identity = mgr.inside(settings['identity_binary'])
    for key, p in [('binary', binary), ('identity_binary', identity)]:
        if mgr.common.sha(p) != settings[key+'_sha256']:
            raise ValueError('reused helper differs: '+key)
    folder = a.run/'z2z-reason'
    folder.mkdir()
    (a.cache/'common').mkdir()
    env = mgr.environment(a.cache/'common')
    gpu = json.loads(subprocess.check_output([str(identity)], env=env, text=True))
    if gpu['count'] != 1 or not gpu['arch'].startswith('gfx936'):
        raise ValueError('expected one gfx936 device')
    record = dict(complete=False, formal=False, gpu=gpu, job_id=env['SLURM_JOB_ID'],
                  started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  note='Instrumented diagnostic durations only; retain formal job 1012931 unchanged.',
                  libraries=cfg['arms'], cases=[], failures=[])
    arm_env = {}
    for arm, spec in cfg['arms'].items():
        install = mgr.inside(spec['install'])
        lib = install/'lib/librocfft.so.0.1'
        if mgr.common.sha(lib) != spec['library_sha256']:
            raise ValueError('library identity differs: '+arm)
        (a.cache/arm).mkdir()
        selected = mgr.environment(a.cache/arm)
        for key in tuple(selected):
            if key == 'ROCFFT_LAYER' or key.startswith('ROCFFT_LOG_'):
                del selected[key]
        selected.update(FFT_TEST_ITERS='30', LD_PRELOAD=str(lib),
                        LD_LIBRARY_PATH=str(install/'lib')+':'+selected['LD_LIBRARY_PATH'])
        loaded = subprocess.check_output(['ldd', str(binary)], env=selected, text=True)
        (folder/('ldd-'+arm+'.txt')).write_text(loaded)
        paths = [Path(line.split('=>')[-1].split()[0]).resolve()
                 for line in loaded.splitlines() if 'librocfft.so' in line]
        if not paths or any(p != lib.resolve() for p in paths):
            raise ValueError('wrong loaded rocFFT library: '+arm)
        arm_env[arm] = selected
    save = lambda: write(folder/'diagnostic-summary.json', record)
    save()
    for index, case in enumerate(cfg['cases']):
        pair = {}
        order = ['official', 'previous', 'candidate']
        if index % 2:
            order.reverse()
        for arm in order:
            try:
                pair[arm] = profile(binary, case['N'], arm_env[arm], folder/str(case['N'])/arm)
                print('PROFILE_PASS', case['N'], arm, flush=True)
            except Exception as error:
                record['failures'].append(dict(N=case['N'], arm=arm, error=type(error).__name__,
                                                message=str(error), returncode=getattr(error, 'returncode', None)))
                print('PROFILE_FAIL', case['N'], arm, str(error), flush=True)
            save()
        if len(pair) == 3:
            record['cases'].append(dict(N=case['N'], arms=pair,
                comparisons={label:compare(pair[b], pair[c]) for label,b,c in
                             [('official_to_EXP129','official','previous'),
                              ('EXP129_to_EXP131','previous','candidate')]}))
            save()
        if index < 2 and record['failures']:
            raise RuntimeError('representative diagnosis failed; see diagnostic-summary.json')
    record.update(complete=not record['failures'],
                  ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save()
    if record['failures']:
        raise RuntimeError('diagnostic failures; see diagnostic-summary.json')


if __name__ == '__main__':
    main()
