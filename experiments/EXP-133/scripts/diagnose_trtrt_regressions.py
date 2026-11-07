"""Matched clean repeats, actual dispatch timings, and PMC for EXP133 regressions."""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools/fft_measurement'),
                str(ROOT / 'experiments/EXP-129/scripts'),
                str(ROOT / 'experiments/EXP-128/scripts')]

from tools.workspace_manager import manager as mgr
import cufft261012_contract as contract
from cc_regression_evidence import actual_sources, pmc_blocks, select_pmc_windows
from cc_v5_regression_common import profile_evidence
from gate_validation_support import read_numerical_outputs, run, write


PROFILER = [mgr.DTK + '/bin/hipprof', '--hip-trace', '--trace-args', '--output-type', '0']
PMC_FLAGS = {'general': '--pmc', 'read': '--pmc-read', 'write': '--pmc-write'}
PMC_REQUIRED = {
    'general': {'vgpr count', 'sgpr count', 'scratch size', 'shared memory size',
                'shared memory bank conflict', 'L1 cache unit is stalled',
                'L2 cache write unit is stalled'},
    'read': {'number of L2 cache read requests', 'size of L2 cache read'},
    'write': {'number of L2 cache write requests', 'size of L2 cache write'},
}


def collect(binary, case, env, folder, cache, profiler=None):
    harness = folder / 'harness'
    harness.mkdir(parents=True)
    argv = [binary, case['N'], 1, case['func']]
    if profiler is not None:
        (folder / 'data').mkdir()
        argv = PROFILER + profiler + ['-o', folder / 'capture', '-d', folder / 'data'] + argv
    with TemporaryDirectory(prefix='trtrt-', dir=cache) as tmp:
        run(argv, dict(env, FFT_TEST_OUT=str(harness), TMPDIR=tmp), folder, 'process')
    stderr = (folder / 'process.err').read_text(errors='replace')
    child = re.search(r'exited with status:\s*(\d+)', stderr)
    check = read_numerical_outputs(harness, case['N'], case['func'], int(child[1]) if child else None)
    values = [float(s['elapsed_ms']) for s in contract.read_samples(harness / 'fft_test_1d.samples.csv')]
    return dict(check=check, samples_ms=values, stats_ms=contract.statistics_for(values))


def trace(binary, case, arm, env, folder, cache):
    meta = folder / 'metadata'
    plan, rtc = meta / 'plan.txt', meta / 'rtc.txt'
    metadata = collect(binary, case, dict(env, ROCFFT_LAYER='40',
                       ROCFFT_LOG_PLAN_PATH=str(plan), ROCFFT_LOG_RTC_PATH=str(rtc)), meta, cache)
    profile = folder / 'trace'
    instrumented = collect(binary, case, env, profile, cache, [])
    events = json.loads((profile / 'capture.json').read_text())['traceEvents']
    plan_text = plan.read_text()
    result, warning = profile_evidence(plan_text, events, case['func'])
    names = result['kernel_names']
    roles = [re.search(r'_trtrt_real_v1_role(8|9|10)_', n) for n in names]
    if arm == 'candidate':
        mgr.require([m[1] for m in roles if m] == ['8', '9', '10'] and roles[0] and roles[-1],
                    'EXP133 compact TRTRT roles did not run in the measured windows')
        mgr.require(names == case['candidate_kernel_names'], 'EXP133 dispatch differs from validation')
    else:
        mgr.require(not any(roles), 'reference unexpectedly executed EXP133 fusion')
    source = rtc.read_text() if rtc.is_file() else ''
    grids = re.findall(r'GridParams\n(.*?)End GridParams', plan_text, re.S)
    final_launch_log = plan_text.rsplit('End GridParams', 1)[-1]
    occupancy = re.findall(r'Kernel occupancy:\s*(\d+)|Can not retrieve occupancy info\.', final_launch_log)
    return dict(trace=result, timestamp_warning=warning, sources=actual_sources(source, names),
                occupancy_limit_blocks_per_cu=[int(n) if n else None for n in occupancy],
                launch_geometry=grids[-1].strip(), plan_sha256=mgr.common.sha(plan),
                metadata_check=metadata['check'], instrumented=instrumented)


def counters(binary, case, env, folder, cache, mode, names):
    checked = collect(binary, case, env, folder, cache, [PMC_FLAGS[mode], '--pmc-type', '0'])
    raw = folder / 'capture.txt'
    windows = select_pmc_windows(pmc_blocks(raw.read_text()), names)
    mgr.require(len(windows) == 30, 'wrong measured PMC window count')
    mgr.require(all(PMC_REQUIRED[mode] <= set(block['fields']) for w in windows for block in w),
                'PMC export is missing fields for an actual kernel')
    write(folder / 'measured-windows.json', dict(mode=mode, windows=windows))
    return dict(check=checked['check'], windows=len(windows), raw_sha256=mgr.common.sha(raw),
                fields=sorted({field for window in windows for block in window for field in block['fields']}))


def library_environments(cfg, binary, identity, env, gpu, folder):
    result = {}
    for arm in contract.arms(cfg):
        spec = cfg['arms'][arm]
        library = mgr.inside(Path(spec['install']) / 'lib/librocfft.so.0.1')
        mgr.require(mgr.common.sha(library) == spec['library_sha256'], 'library identity differs: ' + arm)
        selected = dict(env, LD_PRELOAD=str(library),
                        LD_LIBRARY_PATH=str(library.parent) + ':' + env['LD_LIBRARY_PATH'])
        linked = subprocess.check_output(['ldd', str(binary)], env=selected, text=True)
        (folder / ('ldd-' + arm + '.txt')).write_text(linked)
        paths = {Path(line.split('=>')[-1].split()[0]).resolve()
                 for line in linked.splitlines() if 'librocfft.so' in line}
        mgr.require('not found' not in linked and paths == {library}, 'wrong loaded rocFFT library: ' + arm)
        mgr.require(json.loads(subprocess.check_output([identity], env=selected, text=True)) == gpu,
                    'diagnostic GPU changed: ' + arm)
        result[arm] = selected
    return result


def run_study(cfg, output, cache):
    settings = cfg['trtrt_diagnostic']
    plan = mgr.inside(settings['selection'])
    mgr.require(mgr.common.sha(plan) == settings['selection_sha256'], 'diagnostic selection changed')
    cases = json.loads(plan.read_text())['cases']
    mgr.require([(c['N'], c['func']) for c in cases] == mgr.common.cases(cfg), 'diagnostic case order differs')
    mgr.require(all('candidate' in case['arms'] and len(set(case['arms'])) == len(case['arms'])
                    and set(case['arms']) <= set(cfg['arms']) for case in cases), 'invalid diagnostic arm list')
    binary, identity = (mgr.inside(settings[key]) for key in ('binary', 'identity'))
    for key, path in [('binary', binary), ('identity', identity)]:
        mgr.require(mgr.common.sha(path) == settings[key + '_sha256'], 'diagnostic executable differs: ' + key)

    allocation = mgr.common.single_gpu_allocation(os.environ)
    env = dict(mgr.environment(cache), FFT_TEST_ITERS='30')
    gpu = json.loads(subprocess.check_output([identity], env=env, text=True))
    mgr.require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == 'gfx936', 'single gfx936 required')
    arm_env = library_environments(cfg, binary, identity, env, gpu, output)
    report = dict(complete=False, formal=False, job_id=env['SLURM_JOB_ID'], host=socket.gethostname(),
                  gpu=gpu, allocation=allocation, selection_sha256=settings['selection_sha256'],
                  clean=[], traces=[], pmc=[], failures=[])

    def save():
        write(output / 'diagnostic-result.json', report)

    def attempt(kind, case, arm, phase, operation):
        tag = f"{case['N']}-{case['func']}-{arm}-{phase}"
        folder = output / kind / tag
        entry = dict(N=case['N'], func=case['func'], arm=arm, phase=phase,
                     folder=str(folder), valid=False, library_sha256=cfg['arms'][arm]['library_sha256'])
        try:
            entry.update(operation(folder))
            entry['valid'] = True
        except Exception as error:
            failure = dict(stage=kind, case=tag, message=str(error),
                           returncode=getattr(error, 'returncode', None))
            entry['error'] = failure
            report['failures'].append(failure)
        report[kind].append(entry)
        print(kind, tag, entry['valid'], flush=True)
        save()
        return entry

    save()
    for repeat in range(2):
        order = list(enumerate(cases))
        if repeat:
            order.reverse()
        for index, case in order:
            arms = case['arms'] if (index + repeat) % 2 == 0 else reversed(case['arms'])
            for arm in arms:
                attempt('clean', case, arm, f'repeat-{repeat + 1}',
                        lambda folder: collect(binary, case, arm_env[arm], folder, cache))

    for index, case in enumerate(cases):
        traces = {}
        order = case['arms'] if index % 2 == 0 else reversed(case['arms'])
        for arm in order:
            result = attempt('traces', case, arm, 'trace',
                             lambda folder: trace(binary, case, arm, arm_env[arm], folder, cache))
            if result['valid']:
                traces[arm] = result['trace']['kernel_names']
        for mode_index, mode in enumerate(PMC_FLAGS):
            order = case['arms'] if (index + mode_index) % 2 == 0 else reversed(case['arms'])
            for arm in order:
                if arm in traces:
                    attempt('pmc', case, arm, mode,
                            lambda folder: counters(binary, case, arm_env[arm], folder, cache, mode, traces[arm]))

    expected = sum(len(case['arms']) for case in cases)
    report['complete'] = (not report['failures'] and len(report['clean']) == 2 * expected
                          and len(report['traces']) == expected and len(report['pmc']) == 3 * expected)
    save()
    mgr.require(report['complete'], 'see all case errors in diagnostic-result.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('config', 'run', 'build', 'cache'):
        parser.add_argument('--' + argument, type=Path, required=True)
    args = parser.parse_args()
    run_study(mgr.load(args.config), mgr.inside(args.run), mgr.inside(args.cache))

