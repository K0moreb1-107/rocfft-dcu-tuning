"""Validate EXP132 numerical results and register exchanges in actual dispatches."""
import argparse
import datetime
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/public/home/zhangkewei/zr')
sys.path[:0] = [str(ROOT), str(ROOT/'tools/fft_measurement'),
                str(ROOT/'experiments/EXP-129/scripts'),
                str(ROOT/'experiments/EXP-131/scripts'),
                str(ROOT/'experiments/EXP-132/scripts')]
from tools.workspace_manager import manager as mgr
from tools.workspace_manager.validation_finish import finish
from gate_validation_support import CaseError, read_numerical_outputs, run, write
from cc_dispatch import inspect_dispatch
import validate_radix_arithmetic as arithmetic
import validate_generator as generator

PROFILE = 'exp132-register-exchange-numerical-path'
DEVICE = re.compile(r'__device__ void ((?:forward|inverse)_length(\d+)_(SBRR|SBCC|SBRC|SBCR)_device)\(')
ASSIGN = re.compile(r'(t|R\[\d+\])\s*=\s*(t|R\[\d+\]);')
MARKER = '// register-local Stockham exchange'


def function_body(source, opening):
    depth = 0
    for token in arithmetic.CPP_TOKEN.finditer(source, opening):
        if token.group('skip'):
            continue
        if token[0] == '{':
            depth += 1
        elif token[0] == '}':
            depth -= 1
            if not depth:
                return source[opening+1:token.start()]
    raise ValueError('unclosed generated function')


def inspect_device(body, factors, threads):
    length = math.prod(factors)
    sections = generator.pass_sections(body)
    mgr.require(len(sections) == len(factors), 'missing generated stage sections')
    exchanges = []
    for stage in range(len(factors)-1):
        maps = generator.reference(factors, threads, stage)
        present = MARKER in sections[stage]
        mgr.require(present == (maps is not None), 'register exchange selection differs at stage '+str(stage))
        if not present:
            continue
        tail = sections[stage].split(MARKER, 1)[1]
        mgr.require(not ASSIGN.sub('', tail).strip(), 'exchange contains operations beyond fixed assignments')
        registers = list(range(length//threads))
        temporary = None
        for operation in ASSIGN.finditer(tail):
            dst, src = operation.groups()
            value = temporary if src == 't' else registers[int(src[2:-1])]
            if dst == 't':
                temporary = value
            else:
                registers[int(dst[2:-1])] = value
        mgr.require(all(mapping == dict(enumerate(registers)) for mapping in maps),
                    'actual register assignments differ from LDS ownership at stage '+str(stage))
        prefix = re.split(r'(?:Fwd|Inv)Rad', sections[stage+1], maxsplit=1)[0]
        mgr.require(not any(value in prefix for value in ('lds_complex[', 'lds_real[', '__syncthreads')),
                    'consumer retains an LDS reload or exchange barrier at stage '+str(stage+1))
        exchanges.append(dict(stage=stage, radix=factors[stage], next_radix=factors[stage+1],
                              prefix=math.prod(factors[:stage]), assignments=len(ASSIGN.findall(tail))))
    return exchanges


def inspect_source(source, kernel, expected=None):
    factor_match = re.search(r'_factors_([0-9_]+)_wgs_', kernel)
    thread_match = re.search(r'_tpt_(\d+)', kernel)
    mgr.require(factor_match and thread_match, 'actual Stockham geometry is missing: '+kernel)
    factors = tuple(map(int, factor_match[1].split('_')))
    threads = int(thread_match[1])
    global_start = source.index(kernel+'(')
    global_body = function_body(source, source.index('{', global_start))
    devices = [m for m in DEVICE.finditer(source) if m[1]+'<' in global_body]
    mgr.require(len(devices) == 1, 'expected one called Stockham device function: '+kernel)
    match = devices[0]
    length, tiling = int(match[2]), match[3]
    mgr.require(math.prod(factors) == length, 'factor product differs from called device length')
    if expected:
        mgr.require(length == expected['N'] and tiling == expected['tiling']
                    and list(factors) == expected['factors'] and threads == expected['tpt'],
                    'default dispatch differs from registered optimized configuration: '+kernel)
    body = function_body(source, source.index('{', match.end()))
    exchanges = inspect_device(body, factors, threads)
    mode = re.search(r'\bconst bool lds_is_real\s*=\s*(true|false);', global_body)
    mgr.require(mode, 'actual full/half LDS constant is missing')
    return dict(kernel=kernel, device=match[1], N=length, tiling=tiling,
                factors=list(factors), tpt=threads, half_LDS=mode[1] == 'true',
                exchanges=exchanges, rtc_source_sha256=hashlib.sha256(source.encode()).hexdigest())


def trace_case(binary, case, env, folder, expected):
    n, func = case['N'], case['func']
    profile, metadata = folder/'profile', folder/'metadata'
    harness = profile/'harness'
    for path in (harness, profile/'data', metadata):
        path.mkdir(parents=True)
    selected = dict(env, FFT_TEST_OUT=str(harness), ROCFFT_LAYER='40',
                    ROCFFT_LOG_PLAN_PATH=str(metadata/'plan.txt'),
                    ROCFFT_LOG_RTC_PATH=str(metadata/'rtc.txt'))
    run([mgr.DTK+'/bin/hipprof', '--hip-trace', '--trace-args', '--output-type', '0',
         '-o', profile/'trace', '-d', profile/'data', binary, n, 1, func], selected, profile, 'trace')
    child = re.search(r'exited with status:\s*(\d+)', (profile/'trace.err').read_text())
    numerical = read_numerical_outputs(harness, n, func, int(child[1]) if child else None)
    try:
        plan = (metadata/'plan.txt').read_text()
        events = json.loads((profile/'trace.json').read_text())['traceEvents']
        launches, dispatch = inspect_dispatch(plan, events, func)
        blocks = arithmetic.kernel_blocks((metadata/'rtc.txt').read_text())
        sources = []
        names = list(dict.fromkeys(event['name'] for event in launches))
        for name in names:
            if '_factors_' not in name:
                continue
            mgr.require(name in blocks and len(set(blocks[name])) == 1,
                        'actual dispatch has no unique captured RTC source: '+name)
            sources.append(inspect_source(blocks[name][0], name,
                expected.get(str(n)) if case.get('ordinary') else None))
        mgr.require(any(s['exchanges'] for s in sources), 'no optimized exchange in actual dispatch')
        if case.get('full_LDS'):
            mgr.require(any(s['exchanges'] and not s['half_LDS'] for s in sources),
                        'full LDS representative did not execute the optimized full path')
        targets = case.get('targets', [])
        found = {(s['tiling'], s['N']) for s in sources if s['exchanges']}
        mgr.require(all(tuple(target) in found for target in targets), 'required optimized kernel was not dispatched')
    except Exception as error:
        raise CaseError('actual dispatch/register exchange', str(error)) from error
    return dict(N=n, func=func, check=numerical), dict(
        N=n, func=func, dispatch=dispatch, actual_names=names, source=sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('config', 'build-record', 'run', 'build', 'cache'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--helpers', type=Path)
    args = parser.parse_args()
    cfg = mgr.load(args.config)
    settings = cfg['validation']
    mgr.require(settings['profile'] == PROFILE, 'wrong register exchange validation profile')
    built = json.loads(args.build_record.read_text())
    install = mgr.inside(built['arm']['install'])
    library = install/'lib/librocfft.so.0.1'
    binary = mgr.inside(settings['binary'])
    identity = mgr.inside(settings['identity_binary'])
    for key, path in [('binary', binary), ('identity_binary', identity)]:
        mgr.require(mgr.common.sha(path) == settings[key+'_sha256'], 'reused helper differs: '+key)
    expected = json.loads(mgr.inside(settings['expected_configurations']).read_text())
    env = mgr.environment(args.cache)
    env.update(FFT_TEST_ITERS='30', LD_PRELOAD=str(library),
               LD_LIBRARY_PATH=str(install/'lib')+':'+env['LD_LIBRARY_PATH'])
    gpu = json.loads(subprocess.check_output([str(identity)], env=env, text=True))
    mgr.require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == 'gfx936', 'single gfx936 required')
    folder = args.run/'register-exchange-validation'
    folder.mkdir()
    loaded = subprocess.check_output(['ldd', str(binary)], env=env, text=True)
    (folder/'ldd.txt').write_text(loaded)
    libraries = [Path(line.split('=>')[-1].split()[0]).resolve()
                 for line in loaded.splitlines() if 'librocfft.so' in line]
    mgr.require(libraries and all(p == library.resolve() for p in libraries), 'wrong loaded rocFFT library')
    started = time.monotonic()
    record = dict(complete=False, formal=False, profile=PROFILE, gpu=gpu,
                  source_commit=built['arm']['source_commit'], library_sha256=built['arm']['library_sha256'],
                  numerical=[], dispatch=[], failures=[],
                  start=datetime.datetime.now(datetime.timezone.utc).isoformat())

    def save():
        record['elapsed_seconds'] = time.monotonic()-started
        write(args.run/'register-exchange-validation.json', record)

    try:
        for index, case in enumerate(settings['cases']):
            try:
                numerical, dispatch = trace_case(binary, case, env,
                    folder/(str(case['N'])+'-'+case['func']), expected)
                record['numerical'].append(numerical)
                record['dispatch'].append(dispatch)
                print('REGISTER_EXCHANGE_PASS', case['N'], case['func'], flush=True)
            except Exception as error:
                record['failures'].append(dict(N=case['N'], func=case['func'],
                    stage=getattr(error, 'stage', 'case'), error=type(error).__name__,
                    message=str(error), returncode=getattr(error, 'returncode', None) or 1))
                print('REGISTER_EXCHANGE_FAIL', case['N'], case['func'], str(error), flush=True)
                if index < 2:
                    raise RuntimeError('representative register exchange smoke failed') from error
            save()
        mgr.require(not record['failures'] and len(record['numerical']) == len(settings['cases']),
                    'register exchange validation failures: '+str(record['failures']))
        record['covered_kernels'] = sorted({(s['tiling'], s['N'])
            for case in record['dispatch'] for s in case['source'] if s['exchanges']})
        required = {('SBRR', int(n)) for n in expected} | {('SBRC',243), ('SBCC',1024)}
        mgr.require(required <= set(map(tuple, record['covered_kernels'])), 'incomplete optimized kernel coverage')
        finish(record, built, gpu, env, library, identity)
    except Exception as error:
        record['failure'] = dict(error=type(error).__name__, message=str(error))
        raise
    finally:
        save()
    print(json.dumps(dict(complete=True, cases=len(record['numerical']),
                         optimized_kernels=len(record['covered_kernels']), elapsed_seconds=record['elapsed_seconds'])))


if __name__ == '__main__':
    main()
