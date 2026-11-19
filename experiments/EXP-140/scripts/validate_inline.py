"""Verify actual SBRR dispatches and numerical results before formal timing."""

import argparse
import json
from pathlib import Path

from sbrr_study import Catalogue, checked, dump, linked_library, mgr, prepare_env, profile, read, require, run, same_dispatch


def check_case(case, binary, env, out, cache, catalogue):
    n, func = case['N'], case['func']
    dispatch = profile(binary, n, func, env, out/f'{n}-{func}', cache)
    same_dispatch(case, dispatch)
    objects = catalogue.observe(cache, dispatch)
    require(objects and not any(o['sbrr_calls'] for o in objects), 'SBRR device call remains')
    return dict(N=n, func=func, names=dispatch['names'], geometry=dispatch['geometry'],
                numerical=dispatch['numerical'], objects=[o['sha256'] for o in objects])


def profile_extra(args, env, out, cache, tag):
    path = out/tag
    path.mkdir(parents=True)
    (path/'prof-data').mkdir()
    settings = dict(env, ROCFFT_RTC_CACHE_PATH=str(cache), PRECISION_RESULT=str(path/'numerical.json'))
    run([mgr.DTK+'/bin/hipprof', '--hip-trace', '--trace-args', '--output-type', '0',
         '-o', path/'trace', '-d', path/'prof-data', *args], settings, path/'hipprof.log')
    events = read(path/'trace.json')['traceEvents']
    names = [e['name'] for e in events if e.get('cat') == 'HIPOPS' and '_sbrr' in e['name']]
    require(names, 'Expected a native SBRR dispatch in '+tag)
    return dict(tag=tag, names=names,
                numerical=read(path/'numerical.json') if (path/'numerical.json').is_file() else {'pass': True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'run', 'build', 'cache', 'build-record'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    cfg, built = mgr.load(args.config), read(args.build_record)
    hook = cfg['post_build_validation']
    checked(dict(path=hook['script'], sha256=hook['sha256']))
    for spec in hook['inputs']:
        checked(spec)
    study = cfg['sbrr_validation']
    binary, identity, selection_path, pilot_path, precision = [checked(study[k]) for k in
        ('binary', 'identity', 'selection', 'pilot', 'precision_binary')]
    selection, pilot = read(selection_path), read(pilot_path)
    require(selection['complete'] and pilot['complete'] and selection['source_commit'] == pilot['source_commit'],
            'Original evidence incomplete')
    source = checked(study['layout_source'])
    require(built['complete'] and built['arm']['source_commit'] == cfg['build']['source_commit'], 'Wrong candidate build')
    out = args.run.resolve()/'sbrr-validation'
    out.mkdir()
    env = prepare_env(built['arm'], args.cache, out)
    linked_library(binary, env, out/'ldd.txt')
    linked_library(precision, env, out/'precision-ldd.txt')
    gpu = json.loads(run([identity], env, out/'gpu.json'))
    require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == 'gfx936', 'Expected one gfx936')
    cache = out/'native.db'
    cases = selection['cases']
    hot = next(c for c in cases if c['N'] == 1193859 and c['func'] == 'z2z_1d')
    normal = next(c for c in pilot['cases'] if c['N'] == 70875 and c['func'] == 'z2z_1d')
    cool = dict(N=normal['N'], func=normal['func'], **normal['traces']['original'][0])
    catalogue = Catalogue(out/'objects')
    report = dict(complete=False, gpu=gpu, source_commit=built['arm']['source_commit'],
                  library_sha256=built['arm']['library_sha256'], cases=[], extras=[], failures=[])
    path = args.run/cfg['existing_build_validation']['evidence_record']

    def check(case, stage, operation):
        try:
            return operation()
        except Exception as error:
            report['failures'].append(dict(case=case, stage=stage, error=str(error),
                                           returncode=getattr(error, 'returncode', 1)))
            print('validation failed', report['failures'][-1], flush=True)
            dump(path, report)

    def validate_parent(case):
        result = check(dict(N=case['N'], func=case['func']), 'numerical and dispatch',
                       lambda: check_case(case, binary, env, out, cache, catalogue))
        if result:
            report['cases'].append(result)

    for case in (hot, cool):
        validate_parent(case)
        if report['failures']:
            raise ValueError(f'Smoke validation failed: {report["failures"][-1]}')
    dump(path, report)
    print('validated native abnormal and normal smoke cases', flush=True)

    layout = out/'check-layout'
    install = Path(built['arm']['install'])
    shared = Path(cfg['build']['source_dir'])/'shared'
    run([mgr.DTK+'/bin/hipcc', '-O2', '-std=c++17', '--offload-arch=gfx936', '-mcumode', source,
         '-I'+str(shared), '-I'+str(install/'include'), '-L'+str(install/'lib'),
         '-Wl,-rpath,'+str(install/'lib'), '-lrocfft', '-o', layout], env, out/'compile-layout.log')
    layout_probes = [(mode, [layout, mode]) for mode in ('inplace', 'strided', 'callback')]
    precision_probes = [(f'{n}-{p}-{d}', [precision, n, p, d, 'check']) for n in (2754, 4802)
                        for p in ('fp16', 'fp32') for d in ('forward', 'inverse')]

    def validate_extra(command, tag):
        result = profile_extra(command, env, out, cache, tag)
        require(result['numerical']['pass'], f'Numerical validation failed for {tag}')
        result['objects'] = [obj['sha256'] for obj in catalogue.observe(cache, result)]
        return result

    for tag, command in [*layout_probes, *precision_probes]:
        result = check(tag, 'layout/precision', lambda: validate_extra(command, tag))
        if result:
            report['extras'].append(result)
    dump(path, report)
    require(not report['failures'], f'Layout or precision checks failed: {report["failures"]}')
    print('validated', len(report['extras']), 'layout and precision probes', flush=True)

    for index, case in enumerate((c for c in cases if c is not hot), 3):
        validate_parent(case)
        if index % 15 == 0:
            dump(path, report)
            print('validation', index, len(cases)+1, 'failures', len(report['failures']), flush=True)

    report['catalogue'] = catalogue.entries
    report['complete'] = not report['failures'] and len(report['cases']) == len(cases)+1
    dump(path, report)
    require(report['complete'], f'Validation failed: {report["failures"]}')


if __name__ == '__main__':
    main()
