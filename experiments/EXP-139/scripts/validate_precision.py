"""Validate numerical errors and actual, unforced HIP dispatch in three precisions."""
import re
import subprocess
import sys
from precision_study import ROOT, mgr, args_parser, arguments, read, save, setup, checked

sys.path.insert(0, str(ROOT/'experiments/EXP-129/scripts'))
from cc_dispatch import _index, _launch_geometry, _plan_grid


def launches(events, plan):
    hip = [e for e in events if e.get('cat') == 'HIP']
    markers = sorted((e for e in hip if e['name'] == 'hipEventRecord'), key=_index)
    mgr.require(len(markers) == 2, 'expected one delimited transform')
    start, stop = markers
    thread = lambda e: (e['args']['pid'], e['args']['tid'])
    mgr.require(thread(start) == thread(stop), 'event thread changed')
    within = lambda e: _index(start) < _index(e) < _index(stop)
    host = sorted((e for e in hip if thread(e) == thread(start) and within(e)
                   and 'LaunchKernel' in e['name']), key=_index)
    device = sorted((e for e in events if e.get('cat') == 'HIPOPS'
                     and e['args']['pid'] == start['args']['pid'] and within(e)), key=_index)
    mgr.require(host and [_index(e) for e in host] == [_index(e) for e in device],
                'actual kernel and host launch correlations differ')
    for h, d in zip(host, device):
        mgr.require(h['args']['args'] == d['args']['args'] and int(h['args']['state']) == 0,
                    'actual launch arguments differ')
    grids = re.findall(r'GridParams\n(.*?)End GridParams', plan, re.S)
    mgr.require(grids and _plan_grid(grids[-1]) == tuple(_launch_geometry(e) for e in device),
                'actual launch geometry differs from the plan')
    return [e['name'] for e in device]


def validate_case(probe, env, case, folder):
    folder.mkdir()
    (folder/'data').mkdir()
    numerical = folder/'numerical.json'
    selected = dict(env, PRECISION_RESULT=str(numerical), ROCFFT_LAYER='8',
                    ROCFFT_LOG_PLAN_PATH=str(folder/'plan.txt'))
    command = [mgr.DTK+'/bin/hipprof', '--hip-trace', '--trace-args', '--output-type', '0',
               '-o', str(folder/'trace'), '-d', str(folder/'data')] + arguments(probe, case, 'check')
    with (folder/'profiler.log').open('xb') as log:
        subprocess.run(command, cwd=folder, env=selected, stdout=log, stderr=subprocess.STDOUT, check=True)
    outcome = read(numerical)
    mgr.require(outcome['pass'] is True, 'numerical check failed: '+str(outcome))
    names = launches(read(folder/'trace.json')['traceEvents'], (folder/'plan.txt').read_text())
    shape = case['cc']
    if shape is None:
        mgr.require(all('_cc_local_v6_role' not in name for name in names), 'unexpected real CC fusion: '+str(names))
    else:
        c, q = shape
        roles = case['roles']
        mgr.require(len(names) == 2 and '_sbcc' in names[0] and '_sbrc' in names[1],
                    'expected exactly two CC boundary dispatches: '+str(names))
        for name, role in zip(names, roles):
            mgr.require(f'_cc_local_v6_role{role}_C{c}_Q{q}_' in name and f'_N{case["N"]}_' in name,
                        'unexpected actual real CC dispatch: '+name)
        if case.get('check_register'):
            mgr.require(names[1].endswith('_reg'), 'inverse even row register path missing: '+names[1])
    return dict(case=case, numerical=outcome, actual_names=names)


def main():
    args = args_parser(True)
    cfg, built = read(args.config), read(args.build_record)
    for item in [cfg['post_build_validation']] + cfg['post_build_validation']['inputs']:
        checked(dict(path=item.get('path',item.get('script')), sha256=item['sha256']))
    settings = cfg['precision_study']
    checked(settings['trace_helper'])
    mgr.require(checked(settings['build_record']) == args.build_record.resolve(), 'wrong build record')
    mgr.require(built['complete'] and built['experiment'] == cfg['experiment'] and
                built['job_id'] == settings['build_job_id'], 'wrong build')
    arm = built['arm']
    probe, env, gpu, matrix = setup(settings, arm, args.cache)
    record = dict(complete=False, gpu=gpu, source_commit=arm['source_commit'],
                  library_sha256=arm['library_sha256'], results=[], failures=[])
    out = args.run/cfg['existing_build_validation']['evidence_record']
    for i, case in enumerate(matrix['validation']):
        folder = args.run/f'{i:02d}-{case["N"]}-{case["precision"]}-{case["direction"]}'
        try:
            record['results'].append(validate_case(probe,env,case,folder))
        except Exception as error:
            record['failures'].append(dict(case=case, stage='numerical and HIP trace', error=str(error),
                                           returncode=getattr(error, 'returncode', 1)))
        save(out,record)
        if i < matrix['smoke_count'] and record['failures']:
            raise RuntimeError(str(record['failures']))
    mgr.require(not record['failures'] and len(record['results']) == len(matrix['validation']), str(record['failures']))
    record['complete'] = True
    save(out,record)


if __name__ == '__main__':
    main()
