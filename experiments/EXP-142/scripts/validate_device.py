"""Run one strict numerical pass and record actual EXP142 GPU dispatches."""

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.workspace_manager import manager as mgr


SBRR = re.compile(r'^fft_rtc_(fwd|back)_len_(\d+)_factors_.+?_wgs_(\d+)_tpt_(\d+)_.*?_sbrr(?:_|$)')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked(spec):
    path = mgr.inside(spec['path'])
    mgr.require(mgr.common.sha(path) == spec['sha256'], f'Validation input differs: {path}')
    return path


def read_dispatches(trace, plan, dispatch):
    actual = {}
    names = set()
    planned = {row for block in re.findall(r'GridParams\n(.*?)End GridParams', plan, re.S)
               for row in dispatch._plan_grid(block)}
    mgr.require(planned, 'Missing planned launch geometry')
    for event in trace['traceEvents']:
        if event.get('cat') != 'HIPOPS':
            continue
        name = event['name']
        if name.startswith(('fft_rtc_', 'transpose_rtc_', 'real_')):
            names.add(name)
        match = SBRR.match(name)
        if match is None:
            continue
        direction, length, wgs, tpt = match.groups()
        geometry = dispatch._launch_geometry(event)
        mgr.require(geometry in planned and geometry[3] == int(wgs),
                    f'Dispatched geometry differs from the plan: {name} {geometry}')
        actual[name, geometry] = dict(kernel=name, direction=direction, length=int(length),
                                      tpt=int(tpt), pingpong='_pingpong_' in name,
                                      grid=list(geometry[:3]), block=list(geometry[3:6]),
                                      dynamic_lds_bytes=geometry[6])
    mgr.require(names, 'Missing FFT kernel dispatch events')
    return sorted(names), list(actual.values())


def verify_target(spec, arm, dispatches):
    if 'expected' not in spec:
        return
    expected = spec['expected'][arm]
    direction = 'back' if spec['func'] == 'z2d_1d' else 'fwd'
    target = [item for item in dispatches if item['length'] == expected['length']
              and item['direction'] == direction]
    mgr.require(target, f'Missing expected SBRR length {expected["length"]} ({direction})')
    for item in target:
        mgr.require(all(item[key] == value for key, value in expected.items()),
                    f'Expected {expected}, dispatched {item}')


def run_case(binary, spec, arm, folder, env, dispatch):
    folder.mkdir()
    (folder/'prof-data').mkdir()
    plan_path = folder/'plan.txt'
    settings = dict(env, ROCFFT_LAYER='8', ROCFFT_LOG_PLAN_PATH=str(plan_path))
    n, func = spec['N'], spec['func']
    result = dict(N=n, func=func, returncode=None)
    command = [mgr.DTK+'/bin/hipprof', '--hip-trace', '--trace-args', '--output-type', '0',
               '-o', folder/'trace', '-d', folder/'prof-data', binary, str(n), func]
    try:
        with (folder/'hipprof.log').open('x', encoding='utf-8') as log:
            execution = subprocess.run(command, env=settings, cwd=folder, stdout=log,
                                       stderr=subprocess.STDOUT, timeout=240)
        result['returncode'] = execution.returncode
        mgr.require(execution.returncode == 0, f'hipprof/helper exited {execution.returncode}')
        records = [line.removeprefix('EXP142_CHECK ') for line in (folder/'hipprof.log').read_text().splitlines()
                   if line.startswith('EXP142_CHECK ')]
        mgr.require(len(records) == 1, 'Expected one numerical result from the helper')
        errors = json.loads(records[0])
        a, b = errors['err_a'], errors['err_b']
        result['numerical'] = errors
        mgr.require(math.isfinite(a) and 0 <= a < 1e-9
                    and ((math.isfinite(b) and 0 <= b < 1e-9) if func == 'z2z_1d' else b == -1),
                    f'Numerical error exceeds strict tolerance: {errors}')
        result['kernel_names'], result['sbrr'] = read_dispatches(
            read(folder/'trace.json'), plan_path.read_text(), dispatch)
        verify_target(spec, arm, result['sbrr'])
    except Exception as error:
        result['error'] = str(error)
    return result


def compile_helper(config, built, cache, env, log):
    spec = config['sbrr_validation']
    source, support = (checked(spec[key]) for key in ('source', 'support'))
    install = mgr.inside(built['arm']['install'])
    library = mgr.inside(install/'lib/librocfft.so.0.1')
    mgr.require(mgr.common.sha(library) == built['arm']['library_sha256'], 'Wrong validation library')
    binary = cache/'validate_device'
    with log.open('x', encoding='utf-8') as stream:
        subprocess.run([config['build']['compiler'], '-std=c++17', '-O2',
                        f'-I{install / "include"}', f'-I{support.parent}', source,
                        f'-L{library.parent}', f'-Wl,-rpath,{library.parent}', '-lrocfft', '-o', binary],
                       env=env, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=180)
    env['LD_LIBRARY_PATH'] = str(library.parent) + ':' + env['LD_LIBRARY_PATH']
    linkage = subprocess.check_output(['ldd', binary], env=env, text=True)
    (log.parent/'ldd.txt').write_text(linkage, encoding='utf-8')
    loaded = {Path(line.split('=>')[-1].split()[0]).resolve() for line in linkage.splitlines()
              if 'librocfft.so' in line}
    mgr.require(loaded == {library}, f'Wrong library loaded: {loaded}')
    return binary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'run', 'build', 'cache', 'build-record'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()

    cfg = mgr.load(args.config)
    built = read(mgr.inside(args.build_record))
    requested = built['plan']['source_identity']['requested_commit']
    mgr.require(built['complete'] and requested == cfg['build']['source_commit'],
                'Build provenance does not match this validation')
    spec = cfg['sbrr_validation']
    dispatch_script = checked(spec['dispatch_parser'])
    sys.path.insert(0, str(dispatch_script.parent))
    import cc_dispatch

    env = mgr.environment(args.cache)
    identity = checked(spec['identity'])
    gpu = json.loads(subprocess.check_output([identity], env=env, text=True, timeout=60))
    mgr.require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == cfg['gpu_arch'],
                f'Expected one {cfg["gpu_arch"]} GPU: {gpu}')
    out = mgr.inside(args.run)/'device-validation'
    out.mkdir()
    evidence = dict(complete=False, gpu=gpu, source_commit=built['arm']['source_commit'],
                    requested_source_commit=requested, library_sha256=built['arm']['library_sha256'],
                    smoke=[], cases=[], errors=[])
    failures = evidence['errors']
    try:
        binary = compile_helper(cfg, built, mgr.inside(args.cache), env, out/'compile.log')
        for stage in ('smoke', 'cases'):
            for case in spec[stage]:
                folder = out/f'{stage}-{case["N"]}-{case["func"]}'
                result = run_case(binary, case, spec['arm'], folder, env, cc_dispatch)
                evidence[stage].append(result)
                if 'error' in result:
                    failures.append({key: result[key] for key in ('N', 'func', 'returncode', 'error')}
                                    | {'stage': stage})
                    if stage == 'smoke':
                        raise RuntimeError('Smoke validation failed')
        if failures:
            raise RuntimeError('Device validation failed')
        evidence['complete'] = True
    finally:
        mgr.dumps(args.run/cfg['existing_build_validation']['evidence_record'], evidence)
        print(json.dumps(dict(smoke=len(evidence['smoke']), cases=len(evidence['cases']),
                              errors=failures), ensure_ascii=False))


if __name__ == '__main__':
    main()
