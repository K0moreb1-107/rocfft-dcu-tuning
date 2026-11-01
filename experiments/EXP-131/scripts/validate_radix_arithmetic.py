"""Validate EXP131 strict DP results and the actually dispatched radix arithmetic."""
import argparse
import datetime
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path('/public/home/zhangkewei/zr')
PROFILE = 'exp131-radix-arithmetic-two-checks'
RADICES = (5, 10, 11, 13, 17)
ROLE = {'z2d_1d': (4, 5), 'd2z_1d': (6, 7)}
CASES = {
    100000: dict(C=80, Q=625, factors=([10, 8], [5, 5, 5, 5])),
    69938: dict(C=289, Q=121, factors=([17, 17], [11, 11])),
    70304: dict(C=208, Q=169, factors=([13, 16], [13, 13])),
    68600: dict(C=100, Q=343, factors=([5, 5, 4], None), half_lds=True),
    2725888: dict(C=1024, Q=1331, factors=(None, [11, 11, 11])),
}
BUTTERFLY = re.compile(r'(?:Fwd|Inv)Rad\d+B\d+\Z')
# Ignore comments/spacing, but retain every C++ token, including literals/operators.
CPP_TOKEN = re.compile(
    r'(?P<skip>\s+|//[^\n]*|/\*.*?\*/)'
    r'|(?:u8|u|U|L)?"(?:\\.|[^"\\])*"'
    r"|(?:u8|u|U|L)?'(?:\\.|[^'\\])*'"
    r'|[A-Za-z_][A-Za-z_0-9]*'
    r'|(?:0[xX][0-9A-Fa-f]+(?:\.[0-9A-Fa-f]*)?(?:[pP][+-]?\d+)?'
    r'|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)[A-Za-z_0-9]*'
    r'|>>=|<<=|->\*|\.\.\.|::|->|\+\+|--|&&|\|\||<<|>>|<=|>=|==|!='
    r'|\+=|-=|\*=|/=|%=|&=|\|=|\^=|##|[^\s]', re.S)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tokens(text):
    return [match[0] for match in CPP_TOKEN.finditer(text) if not match.group('skip')]


def token_sha(values):
    return hashlib.sha256('\0'.join(values).encode('utf-8')).hexdigest()


def closing(values, opening, left, right):
    depth = 0
    for index in range(opening, len(values)):
        if values[index] == left:
            depth += 1
        elif values[index] == right:
            depth -= 1
            if not depth:
                return index
    raise ValueError('unclosed C++ ' + left)


def butterfly_definitions(values):
    """Return function bodies and token spans; a call is never a definition."""
    found = {}
    index = 0
    while index + 1 < len(values):
        name = values[index]
        if BUTTERFLY.fullmatch(name) and values[index + 1] == '(':
            last_argument = closing(values, index + 1, '(', ')')
            opening = last_argument + 1
            if opening < len(values) and values[opening] == '{':
                end = closing(values, opening, '{', '}')
                require(name not in found, 'duplicate butterfly definition: ' + name)
                found[name] = dict(body=values[opening:end + 1], begin=index, end=end + 1)
                index = end + 1
                continue
        index += 1
    return found


def calls_outside_butterflies(values, definitions):
    """Exclude every embedded butterfly, including its unused opposite direction."""
    excluded = set()
    for definition in definitions.values():
        excluded.update(range(definition['begin'], definition['end']))
    counts = {}
    for index, value in enumerate(values[:-1]):
        if index not in excluded and BUTTERFLY.fullmatch(value) and values[index + 1] == '(':
            counts[value] = counts.get(value, 0) + 1
    return counts


def kernel_blocks(text):
    pairs = re.findall(r'^// ROCFFT_RTC_BEGIN (\S+)\n(.*?)'
                       r'^// ROCFFT_RTC_END \1\s*$', text, re.M | re.S)
    blocks = {}
    for name, body in pairs:
        blocks.setdefault(name, []).append(body)
    return blocks


def validate_names(names, case, func):
    require(len(names) == 2, 'fused real transform must execute exactly two stages')
    for name, role, length in zip(names, ROLE[func], (case['C'], case['Q'])):
        require('_role%d_' % role in name and '_len_%d_' % length in name,
                'unexpected actual fused stage: ' + name)
        require('_CB' not in name, 'callback kernel is outside this validation scope')


def check_generated_sources(text, names, n, func, expected):
    """Tie each actual launch to its embedded function and generated call sites."""
    case = CASES[n]
    validate_names(names, case, func)
    blocks = kernel_blocks(text)
    direction = 'Fwd' if func == 'd2z_1d' else 'Inv'
    checked = []
    for stage, name in enumerate(names):
        require(name in blocks, 'actual kernel has no captured RTC source: ' + name)
        require(len(set(blocks[name])) == 1, 'ambiguous actual-kernel RTC source: ' + name)
        body = blocks[name][0]
        factor_match = re.search(r'_factors_([0-9_]+)_wgs_', name)
        require(factor_match is not None, 'actual kernel factors are missing: ' + name)
        factors = [int(value) for value in factor_match[1].split('_')]
        planned = case['factors'][stage]
        if planned is not None:
            require(factors == planned, 'actual optimized factors differ: ' + name)
        if stage == 0 and case.get('half_lds'):
            require('_halfLds_' in name, 'radix-5 half-LDS column path was not dispatched')
        require(('_fwd_' if direction == 'Fwd' else '_back_') in name,
                'actual kernel direction differs: ' + name)
        values = tokens(body)
        definitions = butterfly_definitions(values)
        calls = calls_outside_butterflies(values, definitions)
        functions = []
        for radix in sorted(set(factors).intersection(RADICES)):
            function = '%sRad%dB1' % (direction, radix)
            require(function in definitions, 'embedded function missing: ' + function)
            require(definitions[function]['body'] == expected[function],
                    'embedded body differs from submitted source: ' + function)
            require(calls.get(function, 0) > 0,
                    'no generated current-direction call outside butterfly definitions: ' + function)
            functions.append(dict(radix=radix, function=function,
                                  generated_calls=calls[function],
                                  body_token_sha256=token_sha(expected[function])))
        checked.append(dict(kernel=name, factors=factors, functions=functions,
                            rtc_source_sha256=hashlib.sha256(body.encode('utf-8')).hexdigest()))
    return checked


def load_runtime():
    global mgr, finish, CaseError, run, read_numerical_outputs, check_cases, write, inspect_dispatch, contract
    sys.path[:0] = [str(ROOT), str(ROOT/'experiments/EXP-129/scripts'),
                    str(ROOT/'tools/fft_measurement')]
    from tools.workspace_manager import manager as mgr
    from tools.workspace_manager.validation_finish import finish
    from gate_validation_support import CaseError, run, read_numerical_outputs, check_cases, write
    from cc_dispatch import inspect_dispatch
    import cufft261012_contract as contract


def submitted_functions(config):
    build = config['build']
    repo = mgr.inside(build['source_repo'], allow_root=True)
    source = mgr.inside(build['source_dir'])
    relative = source.relative_to(repo)
    commit = build['source_commit']
    require(re.fullmatch(r'[0-9a-f]{40}', commit) is not None, 'submitted source commit required')
    expected, headers = {}, {}
    for radix in RADICES:
        path = (relative/'library/src/device/generator/rtc_radix_functions'/('radix_%d.h' % radix)).as_posix()
        text = subprocess.check_output(['git', '-C', str(repo), 'show', commit + ':' + path], text=True)
        definitions = butterfly_definitions(tokens(text))
        functions = {}
        for direction in ('Fwd', 'Inv'):
            name = '%sRad%dB1' % (direction, radix)
            require(name in definitions, 'submitted header is missing ' + name)
            expected[name] = definitions[name]['body']
            functions[name] = token_sha(expected[name])
        headers[str(radix)] = dict(path=path, sha256=hashlib.sha256(text.encode('utf-8')).hexdigest(),
                                   function_token_sha256=functions)
    return expected, headers


def trace_case(binary, n, func, env, folder, expected):
    profile, data = folder/'profile', folder/'metadata'
    harness = profile/'harness'
    for path in (harness, profile/'data', data):
        path.mkdir(parents=True)
    selected = dict(env, FFT_TEST_OUT=str(harness), ROCFFT_LAYER='40',
                    ROCFFT_LOG_PLAN_PATH=str(data/'plan.txt'), ROCFFT_LOG_RTC_PATH=str(data/'rtc.txt'))
    run([mgr.DTK+'/bin/hipprof', '--hip-trace', '--trace-args', '--output-type', '0',
         '-o', profile/'trace', '-d', profile/'data', binary, n, 1, func], selected, profile, 'trace')
    child = re.search(r'exited with status:\s*(\d+)', (profile/'trace.err').read_text())
    numerical = read_numerical_outputs(harness, n, func, int(child[1]) if child else None)
    try:
        plan = (data/'plan.txt').read_text()
        require('CS_REAL_TRANSFORM_EVEN' in plan and 'CS_KERNEL_STOCKHAM_BLOCK_CC' in plan,
                'actual CC real-transform plan is missing')
        launches, dispatch = inspect_dispatch(plan,
            json.loads((profile/'trace.json').read_text())['traceEvents'], func)
        names = [event['name'] for event in launches]
        validate_names(names, CASES[n], func)
    except Exception as error:
        raise CaseError('dispatch', str(error)) from error
    try:
        source = check_generated_sources((data/'rtc.txt').read_text(), names, n, func, expected)
    except Exception as error:
        raise CaseError('source', str(error)) from error
    return dict(N=n, func=func, check=numerical), dict(
        N=n, func=func, C=CASES[n]['C'], Q=CASES[n]['Q'], actual_names=names,
        dispatch=dispatch, fusion=True, source=source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('config', 'build-record', 'run', 'build', 'cache'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--helpers', type=Path)
    args = parser.parse_args()
    load_runtime()
    config = mgr.load(args.config)
    settings = config['validation']
    mgr.require(settings['profile'] == PROFILE, 'wrong validation profile')
    mgr.require(all(n in CASES for n in settings['sample_N']), 'unregistered radix validation size')
    built = json.loads(args.build_record.read_text())
    install = mgr.inside(built['arm']['install'])
    library = install/'lib/librocfft.so.0.1'
    folder = args.run/'measurement-validation'
    folder.mkdir()
    helpers = args.helpers or args.cache/'helpers'
    helpers.mkdir(parents=True, exist_ok=True)
    env = mgr.environment(args.cache)
    env['FFT_TEST_ITERS'] = '30'
    selected = dict(env, LD_PRELOAD=str(library),
                    LD_LIBRARY_PATH=str(install/'lib')+':'+env['LD_LIBRARY_PATH'])
    started = time.monotonic()
    record = dict(complete=False, formal=False, profile=PROFILE,
        source_commit=built['arm']['source_commit'], library_sha256=built['arm']['library_sha256'],
        expected_source_commit=config['build']['source_commit'], numerical=[], dispatch=[], failures=[],
        sample_N=settings['sample_N'], smoke_N=settings['smoke_N'],
        callbacks_enabled=False, scales=[1.],
        start=datetime.datetime.now(datetime.timezone.utc).isoformat())

    def save():
        record['elapsed_seconds'] = time.monotonic()-started
        write(args.run/'radix-arithmetic-validation.json', record)

    try:
        expected, record['submitted_headers'] = submitted_functions(config)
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
                    lambda n, func: trace_case(binary, n, func, selected,
                                               folder/(str(n)+'-'+func), expected), save)
        record['radix_coverage'] = sorted({function['function']
            for case in record['dispatch'] for stage in case['source'] for function in stage['functions']})
        mgr.require(set(record['radix_coverage']) == set(expected), 'incomplete bidirectional radix coverage')
        finish(record, built, gpu, env, library, identity)
    except Exception as error:
        record['failure'] = dict(error=type(error).__name__, message=str(error))
        raise
    finally:
        save()
    print(json.dumps(dict(complete=True, numerical=len(record['numerical']),
                         dispatch=len(record['dispatch']), radix_coverage=record['radix_coverage'],
                         elapsed_seconds=record['elapsed_seconds'])))


if __name__ == '__main__':
    main()
