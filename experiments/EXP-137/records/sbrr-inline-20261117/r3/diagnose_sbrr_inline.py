"""Compare the native EXP137 z2z SBRR and a force-inlined RTC-only variant."""
import argparse
from contextlib import closing
import hashlib
import json
import math
import re
import shutil
import sqlite3
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path('/public/home/zhangkewei/zr')
sys.path[:0] = [str(ROOT / p) for p in ('.', 'tools/fft_measurement',
                                       'experiments/EXP-129/scripts')]
from tools.workspace_manager import manager as mgr
from cc_dispatch import inspect_dispatch
import cufft261012_contract as contract

CASE_FUNC = 'z2z_1d'
SCHEMES = ['CS_L1D_TRTRT', 'CS_KERNEL_TRANSPOSE', 'CS_KERNEL_STOCKHAM',
           'CS_KERNEL_TRANSPOSE', 'CS_KERNEL_STOCKHAM', 'CS_KERNEL_TRANSPOSE']
RTC_BLOCKS = re.compile(r'^// ROCFFT_RTC_BEGIN (\S+)\n(.*?)\n// ROCFFT_RTC_END \1\s*$', re.M | re.S)
R_HELPER = re.compile(
    r'(\b__device__)(\s+void\s+'
    r'(forward_length\d+_SBRR_device|lds_to_reg_input_length\d+_device|'
    r'lds_from_reg_output_length\d+_device)\s*\('
    r'\s*scalar_type\s*(?:\*\s*R\b|R\s*\[[^]]*\])[^;{}]*?\)\s*\{)')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                         encoding='utf-8')
    temporary.replace(path)


def run(args, env, out, *, data=None, timeout=150):
    out.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(list(map(str, args)), input=data, capture_output=True, env=env,
                               timeout=timeout, cwd=ROOT)
    out.write_bytes(completed.stdout)
    out.with_name(out.name + '.stderr').write_bytes(completed.stderr)
    require(completed.returncode == 0, f'{out}: exit {completed.returncode}')
    return completed.stdout


def fft_output(path, n):
    rows = contract.read_rows(path / 'fft_test_1d.csv')
    samples = contract.read_samples(path / 'fft_test_1d.samples.csv')
    check = contract.read_check(path / 'fft_test_1d.check.csv')
    require(len(rows) == 1, f'{path}: incompatible benchmark output')
    times = contract.validate_process(rows[0], samples, check, n, CASE_FUNC, 30)
    require(max(abs(float(check[k])) for k in ('err_a', 'err_b')) < 1e-9,
            f'{path}: numerical validation failed')
    return dict(numerical=check, events_ms=times)


def inspect_plan(text):
    tail = text.rsplit('ExecPlan:', 1)[-1]
    first = tail.split('GridParams', 1)[0]
    names = re.findall(r'^\s*scheme:\s*(\S+)$', first, re.M)
    if names != SCHEMES:
        return names, None
    fields = ('scheme', 'dimension', 'batch', 'length', 'iStrides', 'oStrides', 'iDist',
              'oDist', 'direction', 'placement', 'array type', 'Direct_to_from_Reg',
              'workgroup_size', 'trans_per_block', 'radices', 'large1D', 'largeTwdBase',
              'largeTwdSteps')
    lines = [' '.join(line.split()) for line in first.splitlines()
             if line.strip().partition(':')[0] in fields]
    grid = re.findall(r'GridParams\n(.*?)End GridParams', tail, re.S)[-1]
    leaf_lengths = [int(x) for x in re.findall(r'^\s*length:\s*(\d+)', first, re.M)]
    return names, dict(fields=lines, grid=grid, lengths=[leaf_lengths[2], leaf_lengths[4]])


def capture(binary, n, env, path):
    path.mkdir(parents=True)
    settings = dict(env, FFT_TEST_OUT=str(path), ROCFFT_LAYER='40',
                    ROCFFT_LOG_PLAN_PATH=str(path / 'plan.txt'),
                    ROCFFT_LOG_RTC_PATH=str(path / 'rtc.txt'))
    run([binary, n, 1, CASE_FUNC], settings, path / 'harness.log')
    plan = (path / 'plan.txt').read_text()
    numerical = fft_output(path, n)['numerical']
    schemes, geometry = inspect_plan(plan)
    return plan, (path / 'rtc.txt').read_text(), schemes, geometry, numerical


def profile(binary, n, env, path, plan):
    path.mkdir(parents=True)
    (path / 'prof-data').mkdir()
    settings = dict(env, FFT_TEST_OUT=str(path))
    run([mgr.DTK + '/bin/hipprof', '--hip-trace', '--trace-args', '--output-type', '0',
         '-o', path / 'trace', '-d', path / 'prof-data', binary, n, 1, CASE_FUNC],
        settings, path / 'hipprof.log')
    result = fft_output(path, n)
    events = json.loads((path / 'trace.json').read_bytes())['traceEvents']
    actual, check = inspect_dispatch(plan, events, CASE_FUNC)
    names = [x['name'] for x in actual]
    require(len(names) == 5 and all(
        'transpose' in name.lower() if i % 2 == 0 else
        name.startswith('fft_rtc_fwd_len_') and 'transpose' not in name.lower()
        for i, name in enumerate(names)), 'expected T–SBRR–T–SBRR–T launches')
    timers = sorted(int(x['args']['index']) for x in events
                    if x.get('cat') == 'HIP' and x.get('name') == 'hipEventRecord')
    dev = sorted((x for x in events if x.get('cat') == 'HIPOPS'),
                 key=lambda x: int(x['args']['index']))
    windows = [[float(x['dur']) for x in dev if start < int(x['args']['index']) < stop]
               for start, stop in zip(timers[20::2], timers[21::2])]
    require(len(windows) == 30 and all(len(w) == 5 and all(t > 0 and math.isfinite(t) for t in w)
                                      for w in windows), 'bad trace durations')
    result.update(kernel_names=names, trace_check=check, stage_samples_us=windows)
    return result


def compiler_tool(name):
    candidates = [shutil.which(name)] + [mgr.DTK + f'/{p}/{name}' for p in
                                       ('bin', 'llvm/bin', 'dcc/bin')]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(name)


def inspect_object(blob, stem, env, notes):
    hsaco = stem.with_suffix('.hsaco')
    hsaco.write_bytes(blob)
    meta = run([notes, '--notes', hsaco], env, stem.with_suffix('.notes')).decode()
    matching = re.findall(r'(?:\.private_segment_fixed_size\s*["\']?:|PrivateSegmentFixedSize:)\s*(\d+)', meta)
    require(len(matching) == 1, f'{hsaco}: cannot read unique private segment metadata')
    assembly = stem.with_suffix('.s')
    run([mgr.DTK + '/bin/hipcc', '-O3', '-std=c++14', '--offload-arch=gfx936',
         '--cuda-device-only', '-mcumode', '-include', 'hip/hip_runtime.h', '-S',
         stem.with_suffix('.hip'), '-o', assembly], env, stem.with_suffix('.asm-compile'))
    asm = assembly.read_text()
    symbols = re.findall(r'^([A-Za-z_]\w*):', asm, re.M)
    core = [s for s in symbols if '_SBRR_device' in s and 'forward_length' in s]
    aux = [s for s in symbols if 'lds_to_reg_input_length' in s or 'lds_from_reg_output_length' in s]
    # On gfx9, private buffer instructions use the scratch V# in s[0:3].
    scratch_ops = re.findall(
        r'^[ \t]+(?:scratch_(?:load|store)\w+|buffer_(?:load|store)\w+[^\n]*\bs\[0:3\])',
        asm, re.M)
    assembly_private = re.search(r'\.private_segment_fixed_size:\s*(\d+)', asm)
    require(assembly_private, f'{assembly}: missing private segment metadata')
    return dict(sha256=sha(blob), private_bytes=int(matching[0]), core_symbols=core,
                r_io_symbols=aux, calls=len(re.findall(r'\bs_swappc_b64\b', asm)),
                explicit_scratch_ops=len(scratch_ops),
                offline_private_bytes=int(assembly_private[1]))


def inline_compare(name, text, original, arch, folder, env, notes, helper):
    kernel = folder / name
    kernel.mkdir(parents=True)
    before_path = kernel / 'before.hip'
    before_path.write_text(text, encoding='utf-8')
    updated, n_replacements = R_HELPER.subn(r'\1 __forceinline__\2', text)
    changed = [match[3] for match in R_HELPER.finditer(text)]
    require(n_replacements and sum('SBRR_device' in fn for fn in changed) == 1,
            f'{name}: cannot identify a unique R-taking SBRR core')
    require(re.search(r'\b__global__\b[^{}]*\b' + re.escape(name) + r'\s*\(', text),
            f'{name}: launch symbol missing from captured RTC source')
    (kernel / 'inline.hip').write_text(updated, encoding='utf-8')
    after = run([helper, arch], env, kernel / 'compile-inline.bin', data=updated.encode())
    require(after.startswith(b'\x7fELF'), f'{name}: invalid candidate code object')
    return after, dict(name=name, changed_declarations=changed, source_before=sha(text.encode()),
        source_after=sha(updated.encode()),
        before=inspect_object(original, kernel / 'before', env, notes),
        after=inspect_object(after, kernel / 'inline', env, notes))


def run_case(case, index, binary, helper, notes, env, root):
    n = case['N']
    folder = root / str(n)
    folder.mkdir()
    native_db, inline_db = (folder / label for label in ('native.db', 'inline.db'))
    native = dict(env, ROCFFT_RTC_CACHE_PATH=str(native_db))
    capture_env = dict(native)
    capture_env.pop('ROCFFT_RTC_CACHE_WRITE_DISABLE', None)
    plan, rtc, schemes, geometry, proof = capture(binary, n, capture_env, folder / 'native-check')
    if geometry is None:
        return dict(N=n, state='excluded_actual_plan', schemes=schemes, numerical=proof)

    first = profile(binary, n, native, folder / 'r1-native', plan)
    names = first['kernel_names']
    selected = set(names[1::2])
    blocks = {}
    for name, src in RTC_BLOCKS.findall(rtc):
        require(name not in blocks or src == blocks[name], f'{name}: conflicting RTC source')
        blocks[name] = src
    require(selected <= blocks.keys(), f'{n}: did not capture SBRR source: {selected - blocks.keys()}')
    actual_lengths = [int(re.search(r'_len_(\d+)_', name)[1]) for name in names[1::2]]
    require(actual_lengths == geometry['lengths'], 'SBRR lengths differ from plan')

    evidence = []
    with closing(sqlite3.connect(native_db)) as original, closing(sqlite3.connect(inline_db)) as modified:
        original.backup(modified)
        for name in sorted(selected):
            rows = original.execute(
                'SELECT arch, hip_version, generator_sum, code FROM cache_v1 WHERE kernel_name=?',
                (name,)).fetchall()
            require(len(rows) == 1, f'{name}: cache did not capture exactly one compiled object')
            arch, hip_ver, generator, before = rows[0]
            require(arch == 'gfx936' and before.startswith(b'\x7fELF'), 'invalid captured code object')
            after, observed = inline_compare(name, blocks[name], before, arch,
                                             folder / 'objects', env, notes, helper)
            evidence.append(observed)
            changed = modified.execute(
                'UPDATE cache_v1 SET code=? WHERE kernel_name=? AND arch=? AND hip_version=? AND generator_sum=?',
                (after, name, arch, hip_ver, generator))
            require(changed.rowcount == 1, f'{name}: one code object was required')
        modified.commit()
        identity = 'SELECT kernel_name,arch,hip_version,generator_sum,code FROM cache_v1'
        old, new = ({row[:4]: sha(row[4]) for row in db.execute(identity)} for db in (original, modified))
        require(old.keys() == new.keys(), 'candidate changed the cache key set')
        changed = {key[0] for key in old if old[key] != new[key]}
        require(changed <= selected, 'a nontarget code object changed')
        require(all(name in {key[0] for key in old} for name in names), 'missing plan kernel in cache')

    inline = dict(env, ROCFFT_RTC_CACHE_PATH=str(inline_db))
    plan_b, rtc_b, _, geometry_b, proof_b = capture(binary, n, inline, folder / 'inline-check')
    require(geometry_b == geometry, 'planner/radix/layout changed')
    hits = set(re.findall(r'^// cache hit for (\S+)', rtc_b, re.M))
    require(set(names) <= hits, f'candidate cache misses: {set(names) - hits}')

    # Trace the same kernels in both directions of the A/B execution order.
    b1 = profile(binary, n, inline, folder / 'r1-inline', plan_b)
    b2 = profile(binary, n, inline, folder / 'r2-inline', plan_b)
    a2 = profile(binary, n, native, folder / 'r2-native', plan)
    require(all(x['kernel_names'] == names for x in (b1, b2, a2)), 'kernel launch names changed')
    return dict(N=n, state='paired', geometry=geometry, kernel_names=names,
                actual_lengths=actual_lengths, modified_code_objects=sorted(changed),
                cache_sha256=dict(native=sha(native_db.read_bytes()), inline=sha(inline_db.read_bytes())),
                numerical=dict(native=proof, inline=proof_b), objects=evidence,
                traces=dict(native=[first, a2], inline=[b1, b2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'run', 'build', 'cache'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    cfg = mgr.load(args.config)
    settings = cfg['sbrr_inline_study']
    binary, identity, helper = [mgr.inside(settings[k]['path']) for k in ('binary', 'identity', 'rtc_helper')]
    for k, path in zip(('binary', 'identity', 'rtc_helper'), (binary, identity, helper)):
        require(sha(path.read_bytes()) == settings[k]['sha256'], f'wrong {k} identity')
    selected = mgr.inside(settings['matrix'])
    require(sha(selected.read_bytes()) == settings['matrix_sha256'], 'wrong requested matrix')
    cases = json.loads(selected.read_bytes())['selected']
    require([(c['N'], CASE_FUNC) for c in cases] == [(c['N'], c['func']) for c in cfg['cases']],
            'request differs from preregistration')
    library_info = cfg['arms']['candidate']
    lib = mgr.inside(Path(library_info['install']) / 'lib/librocfft.so.0.1')
    require(sha(lib.read_bytes()) == library_info['library_sha256'], 'wrong loaded rocFFT library')

    out = args.run / 'inline-study'
    out.mkdir()
    env = mgr.environment(args.cache)
    for key in list(env):
        if key == 'ROCFFT_LAYER' or key.startswith('ROCFFT_LOG_'):
            env.pop(key)
    env.pop('ROCFFT_RTC_CACHE_READ_DISABLE', None)
    env.update(LD_PRELOAD=str(lib), LD_LIBRARY_PATH=str(lib.parent) + ':' + env['LD_LIBRARY_PATH'],
               FFT_TEST_ITERS='30', ROCFFT_RTC_CACHE_WRITE_DISABLE='1',
               ROCFFT_RTC_SYS_CACHE_PATH=str(out / 'no-system-cache.db'))
    ldd = run(['ldd', binary], env, out / 'ldd.txt').decode()
    libraries = [Path(line.split('=>')[-1].split()[0]).resolve()
                 for line in ldd.splitlines() if 'librocfft.so' in line]
    require(libraries and set(libraries) == {lib.resolve()}, 'harness linked to another rocFFT')
    gpu = json.loads(run([identity], env, out / 'gpu.json'))
    require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == 'gfx936', 'one gfx936 required')
    notes = compiler_tool('llvm-readelf')
    result = dict(complete=False, formal=False, job_id=env['SLURM_JOB_ID'],
                  gpu=gpu, library=library_info, planned=len(cases), cases=[])
    result_file = out / 'results.json'
    smoke_passed = False
    for index, case in enumerate(cases):
        try:
            row = run_case(case, index, binary, helper, notes, env, out)
            if row['state'] == 'paired':
                smoke_passed = True
        except Exception as error:
            traceback.print_exc()
            row = dict(N=case['N'], state='failed', error=repr(error))
        result['cases'].append(row)
        dump(result_file, result)
        print(row['N'], row['state'], row.get('error', ''), flush=True)
        if row['state'] == 'failed' and not smoke_passed:
            raise RuntimeError(f'smoke failed: {row}')
    require(smoke_passed, 'no matching TRTRT plan was found')
    result['complete'] = all(row['state'] != 'failed' for row in result['cases'])
    dump(result_file, result)
    require(result['complete'], 'some case operations failed; see results.json')


if __name__ == '__main__':
    main()
