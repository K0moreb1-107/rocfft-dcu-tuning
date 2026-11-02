"""Validate EXP130 numerical results, actual fusion dispatch and generated-code evidence."""
import argparse
import datetime
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/public/home/zhangkewei/zr')
sys.path[:0] = [str(ROOT), str(ROOT/'experiments/EXP-129/scripts'),
                str(ROOT/'tools/fft_measurement')]
from tools.workspace_manager import manager as mgr
from tools.workspace_manager.validation_finish import finish
from cc_dispatch import inspect_dispatch
from gate_validation_support import CaseError, run, read_numerical_outputs, check_cases, write
import cufft261012_contract as contract

PROFILE = 'exp130-boundary-two-checks'
ROLE = {'z2d_1d': (4, 5), 'd2z_1d': (6, 7)}


def kernel_blocks(text):
    return re.findall(r'// ROCFFT_RTC_BEGIN (\S+)\n(.*?)// ROCFFT_RTC_END', text, re.S)


def role_block(text, role):
    for name, body in kernel_blocks(text):
        if '_role%d_' % role in name and '_CB' not in name:
            return name, body
    raise CaseError('source', 'no role %d kernel in the generated sources' % role)


def check_cc_epilogue(name, body):
    """The own value of round i must stay in registers when the export map is lane+reg*tpt."""
    tpt = int(re.search(r'_tpt_(\d+)', name)[1])
    wgs = int(re.search(r'_wgs_(\d+)', name)[1])
    factors = [int(x) for x in re.search(r'_factors_([0-9_]+)_wgs_', name)[1].split('_')]
    c = int(re.search(r'_C(\d+)_Q', name)[1])
    rows = wgs // tpt
    rounds = ((c // 2 + 1) * rows + wgs - 1) // wgs
    registers = max(-(-c // width // tpt) * width for width in factors)
    own = c == factors[-1] * tpt and wgs == tpt * rows and rounds <= registers
    if 'halfLds' not in name:
        mgr.require('cc_saved_real[' not in body, 'full-lds kernel must not keep a real cache')
        return dict(own_register=own, rounds=rounds, shared_real_cache=None)
    declaration = re.search(r'cc_saved_real\[(\d+)\]', body)
    mgr.require(declaration is not None, 'shared real cache missing')
    size = int(declaration[1])
    if own:
        mgr.require(size == rounds, 'own-register reuse did not shrink the shared real cache')
        mgr.require('cc_post_p = R[' in body,
                    'own value is still read back from shared memory')
    else:
        mgr.require(size == 2 * rounds, 'fallback geometry changed its shared real cache')
        mgr.require('cc_post_p = {cc_saved_real[' in body,
                    'fallback geometry lost its own-value read')
    return dict(own_register=own, rounds=rounds, shared_real_cache=size)


def check_row_store(name, body):
    """Only the partial iteration keeps a range guard; only a straddling one keeps a test."""
    q = int(re.search(r'_len_(\d+)_factors_', name)[1])
    tpt = int(re.search(r'_tpt_(\d+)', name)[1])
    mid = (q + 1) // 2
    iterations = (q + tpt - 1) // tpt
    range_guards = [int(x) for x in re.findall(r'if\(cc_spectrum_p0 \+ (\d+) < ' + str(q) + r'\)', body)]
    for offset in range_guards:
        mgr.require(offset + tpt > q, 'a full iteration still carries a range guard')
    mgr.require(len(range_guards) == (1 if q % tpt else 0),
                'range guard count differs from the partial-iteration count')
    straddling = [i for i in range(iterations) if i * tpt < mid <= i * tpt + tpt - 1]
    tests = len(re.findall(r'if\(cc_spectrum_p0 \+ \d+ >= ' + str(mid) + r'\)', body))
    mgr.require(tests == len(straddling),
                'conjugate test count differs from the straddling iterations')
    return dict(iterations=iterations, range_guards=len(range_guards),
                conjugate_tests=tests, straddling_iterations=len(straddling))


def validate_names(names, c, q, func):
    mgr.require(len(names) == 2, 'fused real transform must execute exactly two stages')
    cc_role, row_role = ROLE[func]
    mgr.require('_role%d_' % cc_role in names[0] and '_len_' + str(c) + '_' in names[0],
                'CC stage differs: ' + names[0])
    mgr.require('_role%d_' % row_role in names[1] and '_len_' + str(q) + '_' in names[1],
                'row stage differs: ' + names[1])


def trace_case(binary, case, func, env, folder):
    n, c, q = (case[k] for k in ('N', 'C', 'Q'))
    profile, data = folder/'profile', folder/'metadata'
    harness = profile/'harness'
    for path in (harness, profile/'data', data):
        path.mkdir(parents=True)
    selected = dict(env, FFT_TEST_OUT=str(harness), ROCFFT_LAYER='40',
                    ROCFFT_LOG_PLAN_PATH=str(data/'plan.txt'),
                    ROCFFT_LOG_RTC_PATH=str(data/'rtc.txt'))
    run([mgr.DTK+'/bin/hipprof', '--hip-trace', '--trace-args', '--output-type', '0',
         '-o', profile/'trace', '-d', profile/'data', binary, n, 1, func],
        selected, profile, 'trace')
    child = re.search(r'exited with status:\s*(\d+)', (profile/'trace.err').read_text())
    numerical = read_numerical_outputs(harness, n, func, int(child[1]) if child else None)
    try:
        plan = (data/'plan.txt').read_text()
        mgr.require('CS_REAL_TRANSFORM_EVEN' in plan and 'CS_KERNEL_STOCKHAM_BLOCK_CC' in plan,
                'CC plan missing')
        launches, checked = inspect_dispatch(plan,
            json.loads((profile/'trace.json').read_text())['traceEvents'], func)
        names = [e['name'] for e in launches]
        validate_names(names, c, q, func)
    except CaseError:
        raise
    except Exception as error:
        raise CaseError('dispatch', str(error)) from error
    try:
        text = (data/'rtc.txt').read_text()
        first, second = ROLE[func]
        source = dict(cc=kernel_blocks(text) and role_block(text, first)[0],
                      row=role_block(text, second)[0])
        if func == 'd2z_1d':
            source['cc_epilogue'] = check_cc_epilogue(*role_block(text, first))
            source['row_store'] = check_row_store(*role_block(text, second))
        else:
            mgr.require('cc_folded_value' in role_block(text, first)[1],
                        'unchanged folded-column loader differs')
            source['unchanged_roles'] = True
    except CaseError:
        raise
    except Exception as error:
        raise CaseError('source', str(error)) from error
    return dict(N=n, func=func, check=numerical), dict(N=n, func=func, C=c, Q=q,
        actual_names=names, dispatch=checked, fusion=True, source=source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('config', 'build-record', 'run', 'build', 'cache'):
        parser.add_argument('--'+key, type=Path, required=True)
    a = parser.parse_args()
    settings = mgr.load(a.config)['validation']
    mgr.require(settings['profile'] == PROFILE, 'wrong validation profile')
    built = json.loads(a.build_record.read_text())
    cache = (a.build/'CMakeCache.txt').read_text()
    mgr.require(re.search(r'^ROCFFT_CC_REAL_FUSION:BOOL=ON$', cache, re.M), 'fused build required')
    coverage = mgr.inside(settings['coverage'])
    mgr.require(mgr.common.sha(coverage) == settings['coverage_sha256'], 'coverage changed')
    cases = {x['N']: x for x in json.loads(coverage.read_text())['public']}
    install = mgr.inside(built['arm']['install'])
    library = install/'lib/librocfft.so.0.1'
    folder = a.run/'measurement-validation'
    folder.mkdir()
    helpers = a.cache/'helpers'
    helpers.mkdir()
    env = mgr.environment(a.cache)
    env['FFT_TEST_ITERS'] = '30'
    selected = dict(env, LD_PRELOAD=str(library),
                    LD_LIBRARY_PATH=str(install/'lib')+':'+env['LD_LIBRARY_PATH'])
    started = time.monotonic()
    record = dict(complete=False, formal=False, profile=settings['profile'],
        source_commit=built['arm']['source_commit'], library_sha256=built['arm']['library_sha256'],
        coverage_sha256=mgr.common.sha(coverage), numerical=[], dispatch=[], failures=[],
        callbacks_enabled=False, scales=[1.], start=datetime.datetime.now(datetime.timezone.utc).isoformat())

    def save():
        record['elapsed_seconds'] = time.monotonic()-started
        write(a.run/'boundary-cleanup-validation.json', record)

    try:
        identity, binary = helpers/'device-identity', helpers/'measurement-v3'
        for output, source, flags in [
            (identity, ROOT/'tools/fft_measurement/device_identity.cpp', []),
            (binary, ROOT/'tools/fft_measurement'/contract.SOURCE_NAME,
             ['-I'+str(install/'include'), '-L'+str(install/'lib'),
              '-Wl,-rpath,'+str(install/'lib'), '-lrocfft', '-lstdc++fs'])]:
            run([mgr.DTK+'/bin/hipcc', '-O2', '-std=c++17', '--offload-arch=gfx936', '-mcumode',
                 source, *flags, '-o', output], env, folder, 'compile-'+output.name)
        gpu = json.loads(subprocess.check_output([str(identity)], env=env, text=True))
        mgr.require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == 'gfx936', 'single gfx936 required')
        record['gpu'] = gpu
        check_cases(record, settings['sample_N'], settings['smoke_N'],
                    lambda n, func: trace_case(binary, cases[n], func, selected,
                                               folder/(str(n)+'-'+func)), save)
        finish(record, built, gpu, env, library, identity)
    except Exception as error:
        record['failure'] = dict(error=type(error).__name__, message=str(error))
        raise
    finally:
        save()
    print(json.dumps(dict(complete=True, numerical=len(record['numerical']),
                         dispatch=len(record['dispatch']), elapsed_seconds=record['elapsed_seconds'])))


if __name__ == '__main__':
    main()
