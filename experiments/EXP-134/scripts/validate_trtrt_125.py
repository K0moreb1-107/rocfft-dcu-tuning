"""Check EXP134 numerical output, actual dispatches and unchanged EXP133 FFT geometry."""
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
                str(ROOT/'experiments/EXP-131/scripts')]
from tools.workspace_manager import manager as mgr
from tools.workspace_manager.validation_finish import finish
from gate_validation_support import CaseError, read_numerical_outputs, run, write
from cc_dispatch import inspect_dispatch
from validate_radix_arithmetic import kernel_blocks

PROFILE = 'exp134-trtrt-real-numerical-path'
MARKER = re.compile(r'_trtrt_real_v4_role(8|9|10)_(fwd|back)_N(\d+)_L(\d+)_R(\d+)(?:$|\b)')
NODE = re.compile(r'^( *)scheme:\s+(\S+)\s*$', re.M)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def plan_nodes(text):
    """Parse the last actual execution; indentation defines the printed tree."""
    text = text.rsplit('ExecPlan:', 1)[-1].split('GridParams', 1)[0]
    matches = list(NODE.finditer(text))
    require(matches, 'printed plan has no scheme nodes')
    roots, stack = [], []
    for index, match in enumerate(matches):
        body = text[match.end():matches[index+1].start() if index+1 < len(matches) else len(text)]
        node = dict(scheme=match[2], children=[], text=body)
        for field in ('length', 'batch', 'direction', 'workgroup_size', 'trans_per_block'):
            value = re.search(r'^\s*'+field+r':\s*([0-9 -]+)\s*$', body, re.M)
            node[field] = list(map(int, value[1].split())) if value else None
        radices = re.search(r'\bradices:\s*\[\s*([0-9 ]*)\]', body)
        node['radices'] = list(map(int, radices[1].split())) if radices else None
        direct = re.search(r'\bDirect_to_from_Reg:\s*(\S+)', body)
        node['direct'] = direct[1] if direct else None
        indent = len(match[1])
        while stack and stack[-1][0] >= indent:
            stack.pop()
        (stack[-1][1]['children'] if stack else roots).append(node)
        stack.append((indent, node))
    return roots


def walk(nodes):
    for node in nodes:
        yield node
        yield from walk(node['children'])


def signature(node):
    """Only the native complex FFT geometry/tuning, not physical IO or real twiddles."""
    fields = ('scheme', 'workgroup_size', 'trans_per_block', 'radices', 'direct')
    # Official dimension collapse can move contiguous repeated rows into batch.
    # Canonicalize that representation without discarding either FFT axis.
    length = node['length'] or []
    axes = 2 if node['scheme'] == 'CS_KERNEL_TRANSPOSE' else 1
    return dict({key: node[key] for key in fields}, axes=length[:axes],
                transforms=math.prod(length[axes:])*math.prod(node['batch'] or [1]),
                children=[signature(c) for c in node['children']])


def outer_geometry(plan, case):
    roots = plan_nodes(plan)
    found = [n for n in walk(roots) if n['scheme'] == 'CS_L1D_TRTRT'
             and n['length'] and n['length'][0] == case['N']//2]
    require(len(found) == 1, 'no unique actual outer M-point TRTRT plan')
    outer = found[0]
    children = outer['children']
    tr = bool(children and 'TRFuseShim:' in children[0]['text'])
    rt = bool(children and 'RTFuseShim:' in children[-1]['text'])
    require(len(children) == 5-int(tr)-int(rt), 'unexpected outer TRTRT child structure')
    first = children[0 if tr else 1]
    last = children[-1 if rt else -2]
    middle = children[1 if tr else 2]
    require(first['length'] and last['length']
            and first['length'][0] == case['L'] and last['length'][0] == case['R']
            and math.prod(first['length'])*math.prod(first['batch']) == case['N']//2
            and math.prod(last['length'])*math.prod(last['batch']) == case['N']//2,
            'actual native first/last FFT lengths or transform counts differ')
    require(middle['scheme'] == 'CS_KERNEL_TRANSPOSE', 'middle transpose disappeared')
    recursive = bool(first['children'])
    return dict(L=case['L'], R=case['R'], merge_tr=tr, merge_rt=rt,
                recursive_first=recursive, first=signature(first), last=signature(last))


def inspect_path(plan, names, blocks, case, reference_plan=None):
    """Names here come only from correlated launches inside every event window."""
    mode = case.get('mode', 'trtrt')
    if mode != 'trtrt':
        require(not any(MARKER.search(name) for name in names), 'regression unexpectedly took TRTRT fusion')
        if mode == 'cc':
            roles = [4, 5] if case['func'] == 'z2d_1d' else [6, 7]
            require(len(names) == 2 and all('_cc_local_v6_role'+str(role)+'_' in name
                    for role, name in zip(roles, names)), 'CC regression did not execute both generic roles')
        return dict(mode=mode, actual_names=names)
    tagged = [(i, name, MARKER.search(name)) for i, name in enumerate(names) if MARKER.search(name)]
    require([int(m[1]) for _, _, m in tagged] == [8, 9, 10], 'actual real roles must occur once, in input/middle/output order')
    direction = 'back' if case['func'] == 'z2d_1d' else 'fwd'
    for _, name, match in tagged:
        require(match[2] == direction and tuple(map(int, match.group(3, 4, 5)))
                == (case['N'], case['L'], case['R']), 'actual role geometry or direction differs: '+name)
        require(name in blocks and len(set(blocks[name])) == 1, 'missing unique captured source for actual real role: '+name)
    require(tagged[0][0] == 0 and tagged[-1][0] == len(names)-1,
            'independent processing remains outside the fused pipeline')
    require(tagged[1][1].startswith('transpose_rtc_tile32x8_'), 'middle role must execute the paired transpose')
    middle_source = blocks[tagged[1][1]][0]
    require(all(token in middle_source for token in ('pair_twiddles', 'tr_i', 'tr_v')), 'missing EXP134 paired transpose or reflected phase')
    geometry = outer_geometry(plan, case)
    require(geometry['merge_tr'] == (not tagged[0][1].startswith('transpose_rtc'))
            and geometry['merge_rt'] == (not tagged[-1][1].startswith('transpose_rtc')),
            'actual boundary dispatch and printed TR/RT fusion differ')
    for field in ('merge_tr', 'merge_rt', 'recursive_first'):
        require(geometry[field] == case[field], 'actual class differs from registered '+field)
    if geometry['recursive_first']:
        first_names = names[tagged[0][0]+1:tagged[1][0]]
        require(sum('_factors_' in name for name in first_names) >= 2,
                'recursive first FFT did not execute multiple FFT leaves')
    require(reference_plan is not None, 'missing actual EXP133 comparison plan')
    reference = outer_geometry(reference_plan, case)
    require(geometry == reference, 'native complex decomposition/tuning or existing TR/RT changed versus EXP133')
    return dict(mode=mode, actual_names=names, geometry=geometry,
                reference_geometry=reference, role_source_sha256={name: hashlib.sha256(blocks[name][0].encode()).hexdigest()
                for _, name, _ in tagged})


def trace_case(binary, case, env, folder, reference_plan=None):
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
        launches, correlation = inspect_dispatch(plan, events, func)
        names = [event['name'] for event in launches]
        blocks = kernel_blocks((metadata/'rtc.txt').read_text())
        dispatch = inspect_path(plan, names, blocks, case, reference_plan)
        dispatch.update(N=n, func=func, correlation=correlation)
    except Exception as error:
        raise CaseError('actual TRTRT dispatch/geometry', str(error)) from error
    return dict(N=n, func=func, check=numerical), dispatch


def library_environment(base, arm):
    install = mgr.inside(arm['install'])
    library = install/'lib/librocfft.so.0.1'
    require(mgr.common.sha(library) == arm['library_sha256'], 'library differs from build record')
    return dict(base, LD_PRELOAD=str(library),
                LD_LIBRARY_PATH=str(install/'lib')+':'+base['LD_LIBRARY_PATH']), library


def check_dependencies(settings):
    manifest = mgr.inside(settings['dependency_manifest'])
    require(mgr.common.sha(manifest) == settings['dependency_manifest_sha256'],
            'validation dependency manifest differs')
    entries = json.loads(manifest.read_text())['dependencies']
    require(entries and len({entry['path'] for entry in entries}) == len(entries),
            'empty or duplicate validation dependency list')
    for entry in entries:
        path = mgr.inside(entry['path'])
        require(mgr.common.sha(path) == entry['sha256'],
                'validation dependency differs: '+str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('config', 'build-record', 'run', 'build', 'cache'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--helpers', type=Path)
    args = parser.parse_args()
    settings = mgr.load(args.config)['validation']
    require(settings['profile'] == PROFILE, 'wrong validation profile')
    check_dependencies(settings)
    cases = settings['cases']
    regressions = settings.get('regressions', [])
    expected = {(n, f) for n in settings['sample_N'] for f in ['z2d_1d', 'd2z_1d']}
    require(len(settings['sample_N']) == settings['N_count']
            and len(cases) == len(expected) == 2 * settings['N_count']
            and {(c['N'], c['func']) for c in cases} == expected,
            'expected the registered unique sizes in both directions')
    require(len(cases+regressions) == len({(c['N'],c['func']) for c in cases+regressions}), 'duplicate validation case')
    built = json.loads(args.build_record.read_text())
    reference = json.loads(mgr.inside(settings['reference_build_record']).read_text())
    require(reference['complete'] and reference['arm']['source_commit'] == settings['reference_source_commit']
            and reference['arm']['library_sha256'] == settings['reference_library_sha256'], 'wrong EXP133 reference identity')
    binary, identity = mgr.inside(settings['binary']), mgr.inside(settings['identity_binary'])
    probe_source = mgr.inside(settings['plan_probe_source'])
    for key, path in [('binary', binary), ('identity_binary', identity), ('plan_probe_source', probe_source)]:
        require(mgr.common.sha(path) == settings[key+'_sha256'], 'validation helper differs: '+key)
    base = mgr.environment(args.cache)
    base['FFT_TEST_ITERS'] = '30'
    env, library = library_environment(base, built['arm'])
    ref_env, reference_library = library_environment(base, reference['arm'])
    gpu = json.loads(subprocess.check_output([str(identity)], env=env, text=True))
    require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == 'gfx936', 'single gfx936 required')
    folder = args.run/'trtrt-real-validation'
    folder.mkdir()
    loaded = subprocess.check_output(['ldd', str(binary)], env=env, text=True)
    (folder/'ldd.txt').write_text(loaded)
    libraries = [Path(line.split('=>')[-1].split()[0]).resolve()
                 for line in loaded.splitlines() if 'librocfft.so' in line]
    require(libraries and all(p == library.resolve() for p in libraries), 'wrong candidate library load')
    probe = folder/'plan_probe'
    run([mgr.DTK+'/bin/hipcc', '-std=c++17', '-O2', probe_source,
         '-I'+str(ROOT/'rocm-libraries-rocm-7.2.2/projects/rocfft/library/include'),
         '-L'+str(reference_library.parent), '-lrocfft', '-o', probe], base, folder, 'compile-probe')
    started = time.monotonic()
    record = dict(complete=False, formal=False, profile=PROFILE, gpu=gpu,
                  source_commit=built['arm']['source_commit'], library_sha256=built['arm']['library_sha256'],
                  reference_source_commit=reference['arm']['source_commit'],
                  reference_library_sha256=reference['arm']['library_sha256'],
                  numerical=[], dispatch=[], failures=[],
                  start=datetime.datetime.now(datetime.timezone.utc).isoformat())

    def save():
        record['elapsed_seconds'] = time.monotonic()-started
        write(args.run/'trtrt-real-validation.json', record)

    try:
        for index, case in enumerate(cases+regressions):
            try:
                case_folder = folder/(str(case['N'])+'-'+case['func'])
                reference_plan = None
                if case.get('mode', 'trtrt') == 'trtrt':
                    reference_folder = case_folder/'reference'
                    reference_folder.mkdir(parents=True)
                    reference_file = reference_folder/'plan.txt'
                    selected = dict(ref_env, ROCFFT_LAYER='8', ROCFFT_LOG_PLAN_PATH=str(reference_file))
                    run([probe, case['N'], case['func']], selected, reference_folder, 'plan-probe')
                    reference_plan = reference_file.read_text()
                numerical, dispatch = trace_case(binary, case, env, case_folder, reference_plan)
                record['numerical'].append(numerical)
                record['dispatch'].append(dispatch)
                print('TRTRT_CHECK_PASS', case['N'], case['func'], flush=True)
            except Exception as error:
                record['failures'].append(dict(N=case['N'], func=case['func'],
                    stage=getattr(error, 'stage', 'case'), error=type(error).__name__,
                    message=str(error), returncode=getattr(error, 'returncode', None) or 1))
                print('TRTRT_CHECK_FAIL', case['N'], case['func'], str(error), flush=True)
                if index < 2:
                    raise RuntimeError('representative TRTRT smoke failed') from error
            save()
        require(not record['failures'] and len(record['numerical']) == len(cases+regressions),
                'independent validation failures: '+str(record['failures']))
        require(mgr.common.sha(reference_library) == reference['arm']['library_sha256'], 'EXP133 reference library identity differs')
        finish(record, built, gpu, env, library, identity)
    except Exception as error:
        record['failure'] = dict(error=type(error).__name__, message=str(error))
        raise
    finally:
        save()
    print(json.dumps(dict(complete=True, cases=len(record['numerical']), elapsed_seconds=record['elapsed_seconds'])))


if __name__ == '__main__':
    main()
