"""Trace confirmed regressions with matched runtimes and correlated PMC windows."""
import argparse
from bisect import bisect_left, bisect_right
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiments/EXP-133/scripts'))

from diagnose_trtrt_regressions import (
    collect, library_environments, PMC_FLAGS, PMC_REQUIRED,
)
from cc_dispatch import inspect_dispatch
from cc_regression_evidence import actual_sources, index, pmc_blocks
from cc_v5_regression_common import profile_evidence
from gate_validation_support import write
from tools.workspace_manager import manager as mgr
from validate_trtrt_expanded import plan_nodes, walk


def captured_events(folder):
    return json.loads((folder / 'capture.json').read_text())['traceEvents']


def plan_evidence(text):
    roots = plan_nodes(text)
    fields = ('scheme', 'length', 'batch', 'workgroup_size', 'trans_per_block', 'radices', 'direct')
    nodes = [dict({key: node[key] for key in fields}, child_count=len(node['children']))
             for node in walk(roots)]
    last = text.rsplit('ExecPlan:', 1)[-1].split('GridParams', 1)[0]
    size = re.search(r'Work buffer size:\s*(\d+)', last)
    return dict(schemes=nodes, work_buffer_complex_elements=int(size[1]) if size else None)


def trace_case(binary, case, env, folder, cache):
    meta = folder / 'metadata'
    plan = meta / 'plan.txt'
    rtc = meta / 'rtc.txt'
    raw_metadata = collect(binary, case, dict(env, ROCFFT_LAYER='40',
                           ROCFFT_LOG_PLAN_PATH=str(plan), ROCFFT_LOG_RTC_PATH=str(rtc)), meta, cache)
    profile = folder / 'trace'
    instrumented = collect(binary, case, env, profile, cache, [])
    text = plan.read_text()
    trace, warning = profile_evidence(text, captured_events(profile), case['func'])
    names = trace['kernel_names']
    mgr.require(not any('_trtrt_real_' in name or '_cc_local_' in name for name in names),
                'selected non-real/odd case dispatched an even real fusion')
    structure = plan_evidence(text)
    if case['func'] != 'z2z_1d':
        mgr.require(case['N'] % 2 == 1 and structure['schemes'][0]['scheme'] == 'CS_REAL_TRANSFORM_USING_CMPLX',
                    'odd real plan did not select the expected complex embedding')
    grids = re.findall(r'GridParams\n(.*?)End GridParams', text, re.S)
    source = rtc.read_text() if rtc.is_file() else ''
    return dict(trace=trace, timestamp_warning=warning, sources=actual_sources(source, names),
                plan=structure, launch_geometry=grids[-1].strip(),
                plan_sha256=mgr.common.sha(plan), rtc_sha256=mgr.common.sha(rtc) if rtc.is_file() else None,
                metadata_check=raw_metadata['check'], instrumented=instrumented)


def match_counter_windows(plan, events, blocks, func):
    """Join each counter block with its traced dispatch before selecting event windows."""
    launches, proof = inspect_dispatch(plan, events, func)
    names = [event['name'] for event in launches]
    device = sorted((event for event in events if event.get('cat') == 'HIPOPS'), key=index)
    mgr.require([block['name'] for block in blocks] == [event['name'] for event in device],
                'counter blocks do not match the actual profiled dispatches')
    indexes = [index(event) for event in device]
    records = sorted(index(event) for event in events
                     if event.get('cat') == 'HIP' and event['name'] == 'hipEventRecord')
    windows = []
    for start, stop in zip(records[2*proof['warmups']::2], records[2*proof['warmups']+1::2]):
        window = blocks[bisect_right(indexes, start):bisect_left(indexes, stop)]
        mgr.require([block['name'] for block in window] == names, 'wrong counter sequence in timed window')
        windows.append(window)
    mgr.require(len(windows) == proof['samples'], 'wrong measured counter-window count')
    return names, windows


def counter_case(binary, case, env, folder, cache, mode, plan_path, expected_names):
    result = collect(binary, case, env, folder, cache, [PMC_FLAGS[mode], '--pmc-type', '0'])
    raw = folder / 'capture.txt'
    names, windows = match_counter_windows(plan_path.read_text(), captured_events(folder),
                                           pmc_blocks(raw.read_text()), case['func'])
    if expected_names:
        mgr.require(names == expected_names, 'counter-run dispatch differs from the trace-only run')
    mgr.require(all(PMC_REQUIRED[mode] <= set(block['fields']) for w in windows for block in w),
                'counter export is missing requested fields')
    write(folder / 'measured-windows.json', dict(mode=mode, names=names, windows=windows))
    return dict(check=result['check'], windows=len(windows), kernel_names=names,
                raw_sha256=mgr.common.sha(raw), trace_sha256=mgr.common.sha(folder/'capture.json'))


def run_study(cfg, output, cache):
    settings = cfg['smooth1000_diagnostic']
    selection = mgr.inside(settings['selection'])
    mgr.require(mgr.common.sha(selection) == settings['selection_sha256'], 'diagnostic selection changed')
    selected = json.loads(selection.read_text())
    cases = selected['cases']
    mgr.require([(c['N'], c['func']) for c in cases] == mgr.common.cases(cfg), 'case order differs')
    for case in cases:
        arms = case['arms']
        mgr.require(arms[:2] == ['official', 'candidate'] and len(arms) == len(set(arms))
                    and set(arms) <= set(cfg['arms']), 'invalid diagnostic arms')
    binary, identity = (mgr.inside(settings[key]) for key in ('binary', 'identity'))
    for key, path in [('binary', binary), ('identity', identity)]:
        mgr.require(mgr.common.sha(path) == settings[key + '_sha256'], 'executable differs: ' + key)

    allocation = mgr.common.single_gpu_allocation(os.environ)
    env = dict(mgr.environment(cache), FFT_TEST_ITERS='30')
    gpu = json.loads(subprocess.check_output([identity], env=env, text=True))
    mgr.require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == 'gfx936', 'single gfx936 required')
    arms_env = library_environments(cfg, binary, identity, env, gpu, output)
    report = dict(complete=False, formal=False, job_id=env['SLURM_JOB_ID'], host=socket.gethostname(),
                  gpu=gpu, allocation=allocation, selection_sha256=settings['selection_sha256'],
                  arm_labels=cfg['arm_labels'], clean=[], traces=[], pmc=[], failures=[])
    progress = output / 'diagnostic-progress.jsonl'
    started = time.monotonic()

    def attempt(kind, case, arm, phase, operation):
        tag = f"{case['N']}-{case['func']}-{arm}-{phase}"
        folder = output / kind / tag
        entry = dict(N=case['N'], func=case['func'], arm=arm, phase=phase, folder=str(folder),
                     library_sha256=cfg['arms'][arm]['library_sha256'], valid=False)
        try:
            entry.update(operation(folder))
            entry['valid'] = True
        except Exception as error:
            failure = dict(stage=kind, case=tag, message=str(error), returncode=getattr(error, 'returncode', None))
            entry['error'] = failure
            report['failures'].append(failure)
        report[kind].append(entry)
        with progress.open('a', encoding='utf-8') as f:
            f.write(json.dumps(dict(kind=kind, **entry)) + '\n')
        print(kind, tag, entry['valid'], flush=True)
        return entry

    try:
        for repeat in range(2):
            order = list(enumerate(cases))
            if repeat:
                order.reverse()
            for position, case in order:
                arms = case['arms'][::-1] if (position + repeat) % 2 else case['arms']
                for arm in arms:
                    attempt('clean', case, arm, f'repeat-{repeat + 1}',
                            lambda folder: collect(binary, case, arms_env[arm], folder, cache))

        for position, case in enumerate(cases):
            traces = {}
            arms = case['arms'][::-1] if position % 2 else case['arms']
            for arm in arms:
                traces[arm] = attempt('traces', case, arm, 'trace',
                                      lambda folder: trace_case(binary, case, arms_env[arm], folder, cache))
            if not case['pmc']:
                continue
            for mode_index, mode in enumerate(PMC_FLAGS):
                pair = ['candidate', 'official'] if (position + mode_index) % 2 else ['official', 'candidate']
                for arm in pair:
                    capture = traces[arm]
                    plan_path = Path(capture['folder']) / 'metadata/plan.txt'
                    expected_names = capture.get('trace', {}).get('kernel_names')
                    attempt('pmc', case, arm, mode,
                            lambda folder: counter_case(binary, case, arms_env[arm], folder, cache,
                                                        mode, plan_path, expected_names))

        expected = sum(len(c['arms']) for c in cases)
        pmc_count = 2 * len(PMC_FLAGS) * sum(c['pmc'] for c in cases)
        mgr.require(len(report['clean']) == 2 * expected and len(report['traces']) == expected
                    and len(report['pmc']) == pmc_count, 'missing diagnostic passes')
        mgr.require(json.loads(subprocess.check_output([identity], env=env, text=True)) == gpu,
                    'diagnostic device changed')
        report['complete'] = not report['failures']
    finally:
        report['elapsed_seconds'] = time.monotonic()-started
        write(output / 'diagnostic-result.json', report)
    mgr.require(report['complete'], 'see aggregate diagnostic errors in diagnostic-result.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('config', 'run', 'build', 'cache'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    run_study(mgr.load(args.config), mgr.inside(args.run), mgr.inside(args.cache))
