"""Validate EXP-141 P0 fixes: lds_address swizzle guards and official SBRR 512/1024 configs."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path('/public/home/zhangkewei/zr')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'tools' / 'fft_measurement') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools' / 'fft_measurement'))

from tools.workspace_manager import manager as mgr
import cufft261012_contract as contract


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def checked(spec):
    p = mgr.inside(spec['path'])
    mgr.require(mgr.common.sha(p) == spec['sha256'], f'SHA256 mismatch: {p}')
    return p


def make_env(arm, cache_dir):
    lib = mgr.inside(Path(arm['install']) / 'lib/librocfft.so.0.1')
    mgr.require(mgr.common.sha(lib) == arm['library_sha256'], f'Library SHA256 mismatch: {lib}')
    env = mgr.environment(cache_dir)
    env.update(
        LD_PRELOAD=str(lib),
        LD_LIBRARY_PATH=str(lib.parent) + ':' + env['LD_LIBRARY_PATH'],
        FFT_TEST_ITERS='30',
        ROCFFT_RTC_CACHE_READ_DISABLE='1',
        ROCFFT_RTC_CACHE_WRITE_DISABLE='1',
    )
    return env, lib


def verify_ldd(binary, env, out_file):
    proc = subprocess.run(['ldd', str(binary)], env=env, capture_output=True, text=True, check=True)
    out_file.write_text(proc.stdout, encoding='utf-8')
    loaded = {
        Path(line.split('=>')[-1].strip().split()[0]).resolve()
        for line in proc.stdout.splitlines()
        if 'librocfft.so' in line
    }
    mgr.require(loaded == {Path(env['LD_PRELOAD']).resolve()}, f'Unexpected librocfft linkage: {loaded}')


def parse_rtc_functions(rtc_text):
    """Extract device function bodies (name -> body) from ROCFFT_LOG_RTC_PATH output."""
    funcs = {}
    lines = rtc_text.splitlines()
    sig_re = re.compile(
        r'\b((?:lds_to_reg_input|lds_from_reg_output|forward|inverse)_length\d+[A-Za-z0-9_]*_device)\b'
    )
    i = 0
    while i < len(lines):
        m = sig_re.search(lines[i])
        window = '\n'.join(lines[max(0, i - 3):i + 1])
        if m and '__device__' in window and not lines[i].rstrip().endswith(';'):
            name = m.group(1)
            j = i
            while j < len(lines) and '{' not in lines[j] and ';' not in lines[j]:
                j += 1
            if j >= len(lines) or '{' not in lines[j]:
                i += 1
                continue
            if j >= len(lines):
                break
            depth = 0
            body_lines = []
            while j < len(lines):
                line = lines[j]
                depth += line.count('{') - line.count('}')
                body_lines.append(line)
                j += 1
                if depth <= 0:
                    break
            funcs[name] = '\n'.join(body_lines)
            i = j
        else:
            i += 1
    return funcs


XOR_LINE_RE = re.compile(r'\^\s*\(\(.+\)\s*>>\s*[346]\)')


def run_case(binary, n, func, env, case_dir):
    case_dir.mkdir(parents=True, exist_ok=True)
    plan_log = case_dir / 'plan.txt'
    rtc_log = case_dir / 'rtc.txt'
    run_env = dict(
        env,
        FFT_TEST_OUT=str(case_dir),
        ROCFFT_LAYER='40',
        ROCFFT_LOG_PLAN_PATH=str(plan_log),
        ROCFFT_LOG_RTC_PATH=str(rtc_log),
    )
    proc = subprocess.run(
        [str(binary), str(n), '1', func],
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    (case_dir / 'stdout.txt').write_text(proc.stdout, encoding='utf-8')
    (case_dir / 'stderr.txt').write_text(proc.stderr, encoding='utf-8')

    plan_text = plan_log.read_text(encoding='utf-8', errors='replace') if plan_log.is_file() else ''
    rtc_text = rtc_log.read_text(encoding='utf-8', errors='replace') if rtc_log.is_file() else ''

    result = {
        'N': n,
        'func': func,
        'returncode': proc.returncode,
        'numerical': None,
        'plan_summary': [
            ' '.join(l.split())
            for l in plan_text.splitlines()
            if any(k in l for k in ('scheme:', 'radices:', 'workgroup_size:', 'trans_per_block:', 'length:'))
        ],
        'rtc_functions': {},
        'errors': [],
    }

    if proc.returncode != 0:
        result['errors'].append(f'process exited with {proc.returncode}: {proc.stderr.strip()[:400]}')
        return result

    check_csv = case_dir / 'fft_test_1d.check.csv'
    rows_csv = case_dir / 'fft_test_1d.csv'
    samples_csv = case_dir / 'fft_test_1d.samples.csv'
    try:
        rows = contract.read_rows(rows_csv)
        raw = contract.read_samples(samples_csv)
        chk = contract.read_check(check_csv)
        contract.validate_process(rows[0], raw, chk, n, func, 30)
        result['numerical'] = chk
    except Exception as exc:
        result['errors'].append(f'numerical/contract failure: {exc}')

    funcs = parse_rtc_functions(rtc_text)
    ebtype_active = ('EmbeddedType::Real2C_POST' in rtc_text or 'EmbeddedType::C2Real_PRE' in rtc_text)
    result['ebtype_in_rtc'] = ebtype_active
    for fname, body in funcs.items():
        has_xor = any(XOR_LINE_RE.search(line) for line in body.splitlines())
        result['rtc_functions'][fname] = {'has_xor_swizzle': has_xor}
        if fname.startswith(('lds_to_reg_input_', 'lds_from_reg_output_')) and has_xor:
            result['errors'].append(f'D-1a violation: XOR swizzle present in {fname}')
        if ebtype_active and has_xor:
            result['errors'].append(f'D-1b violation: XOR swizzle present under ebtype != NONE in {fname}')
    return result


def check_expectations(res, expect):
    plan_joined = '\n'.join(res['plan_summary'])
    if expect.get('forbid_rad16'):
        if '[ 16 16 2 ]' in plan_joined or '[ 16 16 4 ]' in plan_joined:
            res['errors'].append('P-1 violation: legacy radix-16 SBRR [ 16 16 2 ]/[ 16 16 4 ] still dispatched')
    for sub in expect.get('require_plan_substring', []):
        if sub not in plan_joined:
            res['errors'].append(f'Expected plan substring missing: {sub}')
    if expect.get('forbid_all_xor'):
        for fname, info in res['rtc_functions'].items():
            if info['has_xor_swizzle']:
                res['errors'].append(f'D-1 ebtype violation: XOR swizzle present in {fname}')
    if expect.get('require_sbcc_xor_length'):
        length = expect['require_sbcc_xor_length']
        pat = re.compile(rf'^(?:forward|inverse)_length{length}_SBCC_device$')
        matched = [
            fname for fname, info in res['rtc_functions'].items()
            if pat.match(fname) and info['has_xor_swizzle']
        ]
        if not matched:
            res['errors'].append(
                f'Expected SBCC XOR swizzle missing for length {length}; saw {list(res["rtc_functions"].keys())}'
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'run', 'build', 'cache', 'build-record'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()

    cfg = mgr.load(args.config)
    built = read_json(args.build_record)
    mgr.require(built.get('complete') is True, 'Build record incomplete')
    mgr.require(built['arm']['source_commit'] == cfg['build']['source_commit'], 'Build source_commit mismatch')

    p0 = cfg['p0_validation']
    binary = checked(p0['binary'])
    identity = checked(p0['identity'])

    out_root = args.run.resolve() / 'p0-validation'
    out_root.mkdir(parents=True, exist_ok=True)
    env, _ = make_env(built['arm'], args.cache)
    verify_ldd(binary, env, out_root / 'ldd.txt')

    gpu = json.loads(subprocess.check_output([str(identity)], env=env, text=True))
    mgr.require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == 'gfx936', f'Unexpected GPU: {gpu}')

    evidence = {
        'complete': False,
        'experiment': cfg['experiment'],
        'source_commit': built['arm']['source_commit'],
        'library_sha256': built['arm']['library_sha256'],
        'gpu': gpu,
        'smoke': [],
        'cases': [],
        'exp140_ebtype_diagnostic': [],
        'errors': [],
    }
    evidence_path = args.run.resolve() / cfg['existing_build_validation']['evidence_record']

    try:
        # Stage A: 2-case smoke gate (fail-fast per AGENTS.md)
        for spec in p0['smoke_cases']:
            res = run_case(binary, spec['N'], spec['func'], env, out_root / 'smoke' / f"{spec['N']}_{spec['func']}")
            check_expectations(res, spec.get('expect', {}))
            evidence['smoke'].append(res)
            if res['errors']:
                evidence['errors'].append({'stage': 'smoke', 'N': spec['N'], 'func': spec['func'], 'errors': res['errors']})
                dump_json(evidence_path, evidence)
                print(json.dumps(evidence['errors'], indent=2, ensure_ascii=False))
                sys.exit(1)

        # Stage B: full minimal matrix (run every case and summarize all errors)
        for spec in p0['cases']:
            res = run_case(binary, spec['N'], spec['func'], env, out_root / 'cases' / f"{spec['N']}_{spec['func']}")
            check_expectations(res, spec.get('expect', {}))
            evidence['cases'].append(res)
            if res['errors']:
                evidence['errors'].append({'stage': 'full', 'N': spec['N'], 'func': spec['func'], 'errors': res['errors']})

        # Diagnostic comparison (non-blocking): record EXP-140 on embedded real ebtype != NONE
        if 'exp140_diagnostic_arm' in p0:
            diag_env, _ = make_env(p0['exp140_diagnostic_arm'], args.cache)
            verify_ldd(binary, diag_env, out_root / 'exp140-ldd.txt')
            for spec in p0.get('exp140_diagnostic_cases', []):
                dres = run_case(
                    binary, spec['N'], spec['func'], diag_env, out_root / 'exp140-diag' / f"{spec['N']}_{spec['func']}"
                )
                evidence['exp140_ebtype_diagnostic'].append(dres)

        evidence['complete'] = len(evidence['errors']) == 0
    finally:
        dump_json(evidence_path, evidence)

    if not evidence['complete']:
        print('VALIDATION FAILED:')
        print(json.dumps(evidence['errors'], indent=2, ensure_ascii=False))
        sys.exit(1)
    print(f'VALIDATION PASSED: {len(evidence["smoke"])} smoke + {len(evidence["cases"])} full cases -> {evidence_path}')


if __name__ == '__main__':
    main()
