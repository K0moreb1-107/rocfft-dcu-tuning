"""Capture native rocFFT dispatches, qualify sizes, and compare RTC attributes."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
import subprocess
import sys
import traceback


ROOT = Path('/public/home/zhangkewei/zr')
EXP137 = ROOT / 'experiments/EXP-137/records'
sys.path[:0] = [str(ROOT), str(ROOT / 'tools/fft_measurement'),
               str(EXP137 / 'sbrr-inline-20261117/r3'), str(EXP137 / 'device-call-audit-20261117')]
from diagnose_sbrr_inline import RTC_BLOCKS, dump, mgr, require, run
from audit_device_calls import object_evidence
from cc_dispatch import _index, _launch_geometry, inspect_dispatch
import cufft261012_contract as contract


FORMS = ('z2z_1d', 'd2z_1d', 'z2d_1d')
CORE = re.compile(r'(?:forward|inverse)_length\d+_SBRR_device')
ATTRIBUTES = {'core': CORE.pattern, 'load': r'lds_to_reg_input_length\d+_device',
              'store': r'lds_from_reg_output_length\d+_device'}
HELPERS = ('load', 'store')
SCHEME_FIELDS = {'scheme', 'dimension', 'batch', 'length', 'outputLength', 'iStrides', 'oStrides',
                 'iDist', 'oDist', 'direction', 'placement', 'array type', 'Direct_to_from_Reg',
                 'workgroup_size', 'trans_per_block', 'radices', 'large1D', 'largeTwdBase',
                 'largeTwdSteps', 'SBRC_Trans_Type', 'Work buffer size'}


def read(path):
    return json.loads(path.read_bytes())


def file_sha(path):
    return mgr.common.sha(path)


def checked(entry):
    path = mgr.inside(entry['path'])
    require(file_sha(path) == entry['sha256'], f'Input differs from registration: {path}')
    return path


def prepare_env(arm, cache, out):
    lib = mgr.inside(Path(arm['install']) / 'lib/librocfft.so.0.1')
    require(file_sha(lib) == arm['library_sha256'], f'Library differs from registration: {lib}')
    env = mgr.environment(cache)
    env.pop('ROCFFT_RTC_CACHE_READ_DISABLE', None)
    env.pop('ROCFFT_RTC_CACHE_WRITE_DISABLE', None)
    env.update(LD_PRELOAD=str(lib), LD_LIBRARY_PATH=str(lib.parent) + ':' + env['LD_LIBRARY_PATH'],
               FFT_TEST_ITERS='30', ROCFFT_RTC_SYS_CACHE_PATH=str(out/'no-system-cache.db'))
    return env


def linked_library(binary, env, out):
    ldd = run(['ldd', binary], env, out).decode()
    entries = {Path(line.split('=>')[-1].split()[0]).resolve() for line in ldd.splitlines()
               if 'librocfft.so' in line}
    require(entries == {Path(env['LD_PRELOAD']).resolve()}, 'incorrect rocFFT library linkage')


def profile(binary, n, func, env, out, cache, *, record_source=False):
    out.mkdir(parents=True)
    (out/'prof-data').mkdir()
    settings = dict(env, FFT_TEST_OUT=str(out), ROCFFT_RTC_CACHE_PATH=str(cache),
                    ROCFFT_LAYER='40' if record_source else '8', ROCFFT_LOG_PLAN_PATH=str(out/'plan.txt'))
    if record_source:
        settings['ROCFFT_LOG_RTC_PATH'] = str(out/'rtc.txt')
    run([mgr.DTK+'/bin/hipprof', '--hip-trace', '--trace-args', '--output-type', '0',
         '-o', out/'trace', '-d', out/'prof-data', binary, n, 1, func], settings, out/'hipprof.log')
    plan = (out/'plan.txt').read_text()
    events = read(out/'trace.json')['traceEvents']
    checked_names, _ = inspect_dispatch(plan, events, func)
    names = [x['name'] for x in checked_names]
    fields = [' '.join(line.split()) for line in plan.rsplit('ExecPlan:', 1)[-1].split('GridParams', 1)[0].splitlines()
              if line.strip().partition(':')[0] in SCHEME_FIELDS or line.strip().startswith('OB_')]
    geometry = [list(_launch_geometry(x)) for x in checked_names]
    timers = sorted(_index(e) for e in events if e.get('cat') == 'HIP' and e.get('name') == 'hipEventRecord')
    dev = sorted((e for e in events if e.get('cat') == 'HIPOPS'), key=_index)
    stages = [[float(e['dur']) for e in dev if start < _index(e) < end]
              for start, end in zip(timers[20::2], timers[21::2])]
    require(len(stages) == 30 and all(len(w) == len(names) and all(math.isfinite(t) and t > 0 for t in w)
                                      for w in stages), 'missing or invalid trace durations')
    rows = contract.read_rows(out/'fft_test_1d.csv')
    raw = contract.read_samples(out/'fft_test_1d.samples.csv')
    check = contract.read_check(out/'fft_test_1d.check.csv')
    require(len(rows) == 1, 'expected one v3 parent timing record')
    samples = contract.validate_process(rows[0], raw, check, n, func, 30)
    return dict(names=names, plan=fields, geometry=geometry, stages_us=stages, events_ms=samples, numerical=check)


def sbrr_names(dispatch):
    return [name for name in dispatch['names'] if name.startswith('fft_rtc_') and '_sbrr' in name]


def cache_row(db, name):
    rows = db.execute('SELECT arch, hip_version, generator_sum, code FROM cache_v1 WHERE kernel_name=?',
                      (name,)).fetchall()
    require(len(rows) == 1 and rows[0][0] == 'gfx936' and rows[0][3].startswith(b'\x7fELF'),
            f'Expected one matching native RTC object for {name}')
    return rows[0]


class Catalogue:
    def __init__(self, folder):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.entries = {}
        self.names = {}

    def add(self, name, blob):
        digest = sha256(blob).hexdigest()
        if digest not in self.entries:
            proof = object_evidence(blob, name, self.folder/(digest + '.hsaco'))
            calls = [call for call in proof['linked_calls'] if '_SBRR_device' in call['callee']]
            self.entries[digest] = dict(name=name, sha256=digest, sbrr_calls=calls, **proof)
        return self.entries[digest]

    def observe(self, cache, dispatch):
        names = sorted(set(sbrr_names(dispatch)))
        if not names:
            return []
        with closing(sqlite3.connect(cache.as_uri()+'?mode=ro', uri=True)) as db:
            return [self.add(name, cache_row(db, name)[3]) for name in names]


def with_inline_attribute(source, attributes):
    modified = source
    for kind in attributes:
        fn = ATTRIBUTES[kind]
        pattern = (r'(\b__device__)(\s+void\s+' + fn + r'\s*\(\s*scalar_type\s*'
                   r'(?:\*\s*R\b|R\s*\[))')
        modified, changed = re.subn(pattern, r'\1 __forceinline__\2', modified)
        require(changed == 1, f'Expected exactly one matching {kind} device function')
    return modified


def compile_variant(base, filepath, variant, attributes, context):
    dispatch, cache, helper, env, cat, folder = context
    source = dict(RTC_BLOCKS.findall(filepath.read_text()))
    case_dir = folder/'sources'
    case_dir.mkdir(exist_ok=True)
    variants = {}
    with closing(sqlite3.connect(cache)) as original, closing(sqlite3.connect(base)) as patched:
        original.backup(patched)
        for name in sorted(set(sbrr_names(dispatch))):
            arch, hip_version, generator, blob = cache_row(original, name)
            require(name in source, f'Missing captured original source for {name}')
            current = with_inline_attribute(source[name], attributes)
            stem = sha256(name.encode()).hexdigest()[:12]
            (case_dir/f'{stem}-native.hip').write_text(source[name])
            (case_dir/f'{stem}-{variant}.hip').write_text(current)
            output = run([helper, arch], env, case_dir/f'{stem}-{variant}.bin', data=current.encode())
            require(output.startswith(b'\x7fELF'), f'Candidate compiler did not produce ELF: {name}')
            variants[name] = cat.add(name, output)
            cursor = patched.execute('UPDATE cache_v1 SET code=? WHERE kernel_name=? AND arch=? '
                                     'AND hip_version=? AND generator_sum=?',
                                     (output, name, arch, hip_version, generator))
            require(cursor.rowcount == 1, 'Expected one cached code object update')
        patched.commit()
    return variants


def same_dispatch(before, after):
    for key in ('names', 'plan', 'geometry'):
        require(before[key] == after[key], f'Changed {key} in the default plan')


def iqr(values):
    q1, _, q3 = statistics.quantiles(values, n=4, method='inclusive')
    return q1, q3


def kernel_samples(dispatch):
    indices = [i for i, n in enumerate(dispatch['names']) if '_sbrr' in n]
    return [sum(w[i] for i in indices) for w in dispatch['stages_us']]


def clearly_faster(a, b):
    return all(iqr(kernel_samples(fast))[1] < iqr(kernel_samples(slow))[0] for fast, slow in zip(a, b))


def test_pilot_case(binary, helper, case, env, out, cat):
    n, func = case['N'], case['func']
    folder = out/f'{n}-{func}'
    original = folder/'original.db'
    original_dispatch = profile(binary, n, func, env, folder/'01-original', original, record_source=True)
    require(sbrr_names(original_dispatch), f'Pilot no longer launches ordinary SBRR: {case}')
    proof = cat.observe(original, original_dispatch)
    trials = {'original': [original_dispatch]}
    objects = {'original': {o['name']: o for o in proof}}
    read_only = dict(env, ROCFFT_RTC_CACHE_WRITE_DISABLE='1')
    contexts = original_dispatch, folder/'01-original/rtc.txt', original, helper, env, cat, folder

    def variant(name, attributes):
        candidate = folder/(name + '.db')
        dispatch, src, *context = contexts
        objects[name] = compile_variant(candidate, src, name, attributes, (dispatch, *context))
        trials[name] = []

    def trial(name, position):
        result = profile(binary, n, func, read_only, folder/f'{position:02d}-{name}',
                         original if name == 'original' else folder/(name + '.db'), record_source=True)
        if name != 'original':
            logs = (folder/f'{position:02d}-{name}'/'rtc.txt').read_text()
            hit = set(re.findall(r'^// cache hit for (\S+)', logs, re.M))
            require(set(sbrr_names(result)) <= hit, f'Unexpected RTC cache miss in {name}')
        same_dispatch(original_dispatch, result)
        trials[name].append(result)

    variant('core', ('core',))
    variant('all', ('core', *HELPERS))
    for pos, name in enumerate(('core', 'all', 'all', 'core', 'original'), 2):
        trial(name, pos)
    linked = [x for x in proof if x['sbrr_calls']]
    for mode in ('core', 'all'):
        require(not any(o['sbrr_calls'] for o in objects[mode].values()),
                f'{case}: {mode} retains an independent SBRR call')
    needed = set()
    if linked and clearly_faster(trials['all'], trials['core']):
        for h in HELPERS:
            variant('core-' + h, ('core', h))
        for pos, name in enumerate(('core-load', 'core-store', 'core-store', 'core-load'), 7):
            trial(name, pos)
        for h in HELPERS:
            other = next(k for k in HELPERS if k != h)
            if clearly_faster(trials['core-' + h], trials['core']) or clearly_faster(trials['all'], trials['core-' + other]):
                needed.add(h)
        require(needed and (len(needed) == 2 or not clearly_faster(trials['all'], trials['core-' + next(iter(needed))])),
                f'{case}: unresolved helper benefit')
    if linked:
        recommendation = 'all' if len(needed) == 2 else ('core-' + next(iter(needed)) if needed else 'core')
        require(all(statistics.median(kernel_samples(test)) < statistics.median(kernel_samples(control))
                    for test, control in zip(trials[recommendation], trials['original'])),
                f'{case}: inner FFT gain did not repeat')
    return dict(case, objects=objects, traces=trials, needed_helpers=sorted(needed), linked=bool(linked))


def qualify(matrix, binary, env, out, cat):
    cache = out/'native.db'
    selected, scanned, failures = [], [], []
    parents = [*matrix['preferred'], *(dict(N=n, priority=[]) for n in matrix['fallback'])]
    for row in parents:
        n = row['N']
        available = FORMS if n > 1 and n % 2 == 0 else FORMS[:1]
        preferred = [f for f in available if f in row['priority']]
        accepted = []
        for func in [*preferred, *(f for f in available if f not in preferred)]:
            base = out/'dispatch'/f'{n}-{func}'
            try:
                dispatch = profile(binary, n, func, env, base, cache)
                entries = cat.observe(cache, dispatch)
                hits = [entry for entry in entries if entry['sbrr_calls']]
                scanned.append(dict(N=n, func=func, objects=[e['sha256'] for e in entries], qualified=bool(hits)))
                if hits:
                    accepted.append(dict(N=n, func=func, names=dispatch['names'], plan=dispatch['plan'],
                                         geometry=dispatch['geometry'], numerical=dispatch['numerical'],
                                         objects=[e['sha256'] for e in entries], hits=[e['sha256'] for e in hits]))
            except Exception as error:
                failures.append(dict(N=n, func=func, error=str(error)))
                print('screen error', n, func, repr(error), flush=True)
                if len(failures) == 3 and not selected:
                    raise
        selected.extend(accepted)
        if len({case['N'] for case in selected}) >= matrix['goal']:
            break
        if len(scanned) % 18 < len(available):
            dump(out/'progress.json', dict(parents=len({case['N'] for case in selected}),
                directional_cases=len(selected), scanned=len(scanned), failed=len(failures)))
            print('screen', n, 'accepted parents', len({case['N'] for case in selected}),
                  'directional cases', len(selected), 'scanned', len(scanned), flush=True)
    require(selected, 'No baseline SBRR case qualified')
    return dict(cases=selected, scanned=scanned, failures=failures, catalogue=cat.entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'run', 'build', 'cache'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    cfg = mgr.load(args.config)
    study = cfg['sbrr_inline_study']
    out = args.run.resolve()/'sbrr-study'
    out.mkdir()
    env = prepare_env(cfg['arms']['previous'], args.cache, out)
    binary, identity, helper, matrix = [checked(study[name]) for name in ('binary', 'identity', 'helper', 'matrix')]
    matrix = read(matrix)
    linked_library(binary, env, out/'ldd.txt')
    gpu = json.loads(run([identity], env, out/'gpu.json'))
    require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == 'gfx936', 'expected one gfx936')
    result = dict(job_id=env['SLURM_JOB_ID'], gpu=gpu, source_commit=matrix['source_commit'])
    if study['mode'] == 'pilot':
        result.update(complete=False, cases=[], failures=[])
        cat = Catalogue(out/'objects')
        for index, case in enumerate(matrix['pilot']):
            try:
                row = test_pilot_case(binary, helper, case, env, out, cat)
                result['cases'].append(row)
                print('pilot', case, 'linked', row['linked'], 'helpers', row['needed_helpers'], flush=True)
            except Exception as error:
                traceback.print_exc()
                result['failures'].append(dict(case, error=str(error)))
            dump(out/'pilot.json', result)
            if index < 2 and result['failures']:
                break
        require(not result['failures'], f'Pilot failed: {result["failures"]}')
        require(any(r['linked'] for r in result['cases']), 'The EXP139 pilot did not reproduce the issue')
        result['attributes'] = ['core', *[h for h in HELPERS if any(h in r['needed_helpers'] for r in result['cases'])]]
        result['complete'] = True
        dump(out/'pilot.json', result)
    else:
        require(study['mode'] == 'screen', 'unknown study mode')
        result.update(qualify(matrix, binary, env, out, Catalogue(out/'objects')))
        result.update(complete=True, unique_parents=len({c['N'] for c in result['cases']}))
        dump(out/'selection.json', result)
        dump(out/'progress.json', dict(parents=result['unique_parents'], directional_cases=len(result['cases']),
             scanned=len(result['scanned']), failed=len(result['failures'])))


if __name__ == '__main__':
    main()
