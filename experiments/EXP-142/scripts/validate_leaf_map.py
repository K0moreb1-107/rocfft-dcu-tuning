"""Check one numerical pass and the selected EXP142 v3 dispatches."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import validate_device as base

mgr = base.mgr


def validate_case(binary, case, folder, env, dispatch):
    result = base.run_case(binary, case, 'candidate', folder, env, dispatch)
    if 'error' in result:
        return result
    expected = set(case['expected_kernels'])
    actual = set(result['kernel_names'])
    missing = sorted(expected - actual)
    # The complex numerical check also dispatches a separate inverse plan.
    unexpected = sorted(actual - expected) if case['func'] != 'z2z_1d' else []
    if missing or unexpected:
        result['error'] = f'Dispatch mismatch, missing {missing}, unexpected {unexpected}'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'run', 'build', 'cache', 'build-record'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()

    cfg = mgr.load(args.config)
    for item in cfg['post_build_validation']['inputs']:
        base.checked(item)
    built = base.read(mgr.inside(args.build_record))
    requested = built['plan']['source_identity']['requested_commit']
    mgr.require(built['complete'] and requested == cfg['build']['source_commit'],
                'Build provenance does not match this validation')
    spec = cfg['sbrr_validation']
    matrix = base.read(base.checked(spec['matrix']))
    dispatch_script = base.checked(spec['dispatch_parser'])
    sys.path.insert(0, str(dispatch_script.parent))
    import cc_dispatch

    env = mgr.environment(args.cache)
    identity = base.checked(spec['identity'])
    gpu = json.loads(subprocess.check_output([identity], env=env, text=True, timeout=60))
    mgr.require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == cfg['gpu_arch'],
                f'Expected one {cfg["gpu_arch"]} GPU: {gpu}')
    out = mgr.inside(args.run)/'device-validation'
    out.mkdir()
    evidence = dict(complete=False, gpu=gpu, source_commit=built['arm']['source_commit'],
                    requested_source_commit=requested, library_sha256=built['arm']['library_sha256'],
                    smoke=[], cases=[], errors=[])
    try:
        binary = base.compile_helper(cfg, built, mgr.inside(args.cache), env, out/'compile.log')
        for stage in ('smoke', 'cases'):
            for case in matrix[stage]:
                folder = out/f'{stage}-{case["N"]}-{case["func"]}'
                result = validate_case(binary, case, folder, env, cc_dispatch)
                evidence[stage].append(result)
                if 'error' in result:
                    evidence['errors'].append(dict(
                        N=case['N'], func=case['func'], stage=stage,
                        returncode=result['returncode'] or 1, error=result['error']))
                    if stage == 'smoke':
                        raise RuntimeError('Smoke validation failed')
        if evidence['errors']:
            raise RuntimeError('Device validation failed')
        evidence['complete'] = True
    finally:
        mgr.dumps(args.run/cfg['existing_build_validation']['evidence_record'], evidence)
        print(json.dumps(dict(smoke=len(evidence['smoke']), cases=len(evidence['cases']),
                              errors=evidence['errors']), ensure_ascii=False))


if __name__ == '__main__':
    main()
