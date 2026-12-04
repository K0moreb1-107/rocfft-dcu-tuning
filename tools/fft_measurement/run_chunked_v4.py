"""v4 chunked persistent-process measurement orchestrator with official archive & resume."""
import argparse
import csv
import datetime
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import OFFICIAL_COMMIT, OFFICIAL_SHA, ROOT, inside, require, sha, single_gpu_allocation
from official_archive import (
    ALLOWED_ARCHIVE_CHECKS,
    append_official_archive,
    load_official_archive,
    missing_official_cases,
)
from summarize_v4 import build_summary
from v4_contract import (
    CHUNK_OUT_FIELDS,
    ITERS,
    OFFICIAL_ARCHIVE_DIR,
    POLICY,
    SOURCE_NAME,
    WARMUPS,
    build_chunks,
    compute_anchor_drift,
    load_cases_from_config,
    validate_v4_config,
    write_json_atomic,
)

DTK = Path('/public/software/compiler/dtk-26.04')


def _clean_base_env():
    env = os.environ.copy()
    for k in ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'LD_DEBUG', 'LD_DEBUG_OUTPUT',
              'ROCFFT_RTC_CACHE_PATH', 'ROCFFT_RTC_CACHE_READ_DISABLE',
              'ROCFFT_RTC_CACHE_WRITE_DISABLE', 'FFT_TEST_OUT', 'FFT_TEST_ITERS'):
        env.pop(k, None)
    bad = [k for k in env if k.startswith('ROCFFT_')]
    require(not bad, 'unexpected ROCFFT_* env overrides present: ' + ', '.join(bad))
    env['HIP_PATH'] = str(DTK)
    env['ROCM_PATH'] = str(DTK)
    env['HIP_PLATFORM'] = 'amd'
    env['PATH'] = str(DTK / 'bin') + ':' + env.get('PATH', '')
    env['LD_LIBRARY_PATH'] = ':'.join(str(p) for p in (DTK / 'hip/lib', DTK / 'dcc/comgr/lib64', DTK / 'lib'))
    return env


def _arm_env(base_env, *, arm_name, install_dir, lib_sha, job_id, use_rtc_cache=True):
    lib_dir = inside(Path(install_dir) / 'lib')
    lib_file = inside(lib_dir / 'librocfft.so.0.1')
    require(sha(lib_file) == lib_sha, '%s librocfft.so.0.1 sha256 mismatch' % arm_name)
    env = base_env.copy()
    env['LD_PRELOAD'] = str(lib_file)
    env['LD_LIBRARY_PATH'] = str(lib_dir) + ':' + base_env['LD_LIBRARY_PATH']
    if use_rtc_cache:
        cache_path = Path('/dev/shm') / ('rocfft_v4_rtc_%s_%s_%s.db' % (job_id, arm_name, lib_sha[:12]))
        env['ROCFFT_RTC_CACHE_PATH'] = str(cache_path)
    else:
        cache_path = None
        env['ROCFFT_RTC_CACHE_READ_DISABLE'] = '1'
        env['ROCFFT_RTC_CACHE_WRITE_DISABLE'] = '1'
    return env, cache_path


def _compile_v4(binary_path, official_install, base_env):
    binary_path = Path(binary_path)
    binary_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = binary_path.with_suffix('.meta.json')
    src = HERE / SOURCE_NAME
    src_sha = sha(src)
    if binary_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            if meta.get('source_sha256') == src_sha:
                return binary_path
        except Exception:
            pass
    inc = inside(Path(official_install) / 'include')
    lib = inside(Path(official_install) / 'lib')
    cmd = [
        str(DTK / 'bin/hipcc'), '-O3', '-std=c++17', '--offload-arch=gfx936',
        str(src), '-I' + str(inc), '-L' + str(lib), '-Wl,-rpath,' + str(lib),
        '-lrocfft', '-lstdc++fs', '-o', str(binary_path),
    ]
    subprocess.check_call(cmd, env=base_env)
    write_json_atomic(meta_path, {'source_sha256': src_sha, 'built_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
    return binary_path


def _compile_v3(binary_path, official_install, base_env):
    binary_path = Path(binary_path)
    binary_path.parent.mkdir(parents=True, exist_ok=True)
    if binary_path.exists():
        return binary_path
    src = HERE / 'fft_test_1d_cufft261012.cpp'
    inc = inside(Path(official_install) / 'include')
    lib = inside(Path(official_install) / 'lib')
    cmd = [
        str(DTK / 'bin/hipcc'), '-O3', '-std=c++17',
        str(src), '-I' + str(inc), '-L' + str(lib), '-Wl,-rpath,' + str(lib),
        '-lrocfft', '-lstdc++fs', '-o', str(binary_path),
    ]
    subprocess.check_call(cmd, env=base_env)
    return binary_path


def _write_cases_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['func', 'N', 'batch', 'role', 'do_check'])
        for fn, n, b, role in rows:
            w.writerow([fn, n, b, role, 1])


def _read_out_csv(path):
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with p.open(newline='', encoding='utf-8') as f:
        r = csv.DictReader(f)
        for row in r:
            if row.get('func') and row.get('N') and row.get('median_ms') and row.get('samples_ms'):
                rows.append(row)
    return rows


def default_subprocess_runner(binary_path, in_csv, out_csv, check_mode, env):
    cmd = [str(binary_path), '--cases', str(in_csv), '--out', str(out_csv), '--check-mode', check_mode]
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.returncode, proc.stderr[-800:] if proc.stderr else ''


def run_chunk_with_isolation(runner_fn, *, arm, chunk_id, rows, work_dir, check_mode, depth=0):
    """Run one chunk; on crash, keep flushed rows and binary-split remaining cases."""
    work_dir = Path(work_dir)
    suffix = '' if depth == 0 else ('_d%d_%d' % (depth, abs(hash(tuple(rows))) % 100000))
    in_csv = work_dir / ('%s%s.in.csv' % (chunk_id, suffix))
    out_csv = work_dir / ('%s%s.out.csv' % (chunk_id, suffix))
    _write_cases_csv(in_csv, rows)

    rc, err_msg = runner_fn(in_csv, out_csv, check_mode)
    flushed = _read_out_csv(out_csv)

    if rc == 0 and len(flushed) == len(rows):
        return flushed, []

    collected = list(flushed)
    errors = []
    k = len(flushed)
    remaining = rows[k:]

    if not remaining:
        return collected, errors

    if rc != 0:
        if depth > 0:
            body = [r for r in remaining if r[3] == 'case']
            if not body:
                return collected, errors
            remaining = body
        if len(remaining) == 1:
            fn, n, b, role = remaining[0]
            if role == 'case':
                errors.append({
                    'arm': arm, 'func': fn, 'N': n, 'batch': b,
                    'stage': 'crash', 'returncode': rc, 'check': 'CRASH', 'err_a': '',
                    'message': err_msg.replace('\n', ' ').strip()[:300],
                })
            return collected, errors

        if depth == 0:
            rem_cases = [r for r in remaining if r[3] == 'case']
            if not rem_cases:
                return collected, errors
            remaining = rem_cases

        mid = len(remaining) // 2
        r1, e1 = run_chunk_with_isolation(runner_fn, arm=arm, chunk_id=chunk_id + '_L',
                                          rows=remaining[:mid], work_dir=work_dir,
                                          check_mode=check_mode, depth=depth + 1)
        r2, e2 = run_chunk_with_isolation(runner_fn, arm=arm, chunk_id=chunk_id + '_R',
                                          rows=remaining[mid:], work_dir=work_dir,
                                          check_mode=check_mode, depth=depth + 1)
        return collected + r1 + r2, errors + e1 + e2

    for fn, n, b, role in remaining:
        if role == 'case':
            errors.append({
                'arm': arm, 'func': fn, 'N': n, 'batch': b,
                'stage': 'incomplete', 'returncode': rc, 'check': 'CRASH', 'err_a': '',
                'message': 'chunk exited 0 with missing tail row',
            })
    return collected, errors


def run_arm_chunks(*, arm, cases, binary_path, install_dir, lib_sha, job_id, run_dir,
                   check_mode, base_env, seed=20261203, chunk_size=200, large_chunk_size=100):
    chunks_dir = Path(run_dir) / 'chunks' / arm
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunks = build_chunks(cases, seed=seed, chunk_size=chunk_size, large_chunk_size=large_chunk_size)

    env, cache_path = _arm_env(base_env, arm_name=arm, install_dir=install_dir, lib_sha=lib_sha, job_id=job_id, use_rtc_cache=True)
    if cache_path and cache_path.exists():
        cache_path.unlink()

    all_rows = []
    all_errors = []
    all_drifts = []
    t0 = time.monotonic()

    try:
        def runner(in_csv, out_csv, cm):
            return default_subprocess_runner(binary_path, in_csv, out_csv, cm, env)

        for idx, ch_rows in enumerate(chunks):
            cid = 'chunk_%04d' % idx
            done_flag = chunks_dir / (cid + '.done.json')
            final_csv = chunks_dir / (cid + '.final.csv')

            if done_flag.exists() and final_csv.exists():
                done_meta = json.loads(done_flag.read_text(encoding='utf-8'))
                if done_meta.get('chunk_id') == cid:
                    rows = _read_out_csv(final_csv)
                    all_rows.extend(rows)
                    all_errors.extend(done_meta.get('errors', []))
                    all_drifts.extend(done_meta.get('drifts', []))
                    continue

            rows, errs = run_chunk_with_isolation(
                runner, arm=arm, chunk_id=cid, rows=ch_rows, work_dir=chunks_dir, check_mode=check_mode
            )

            for r in rows:
                if r.get('role', 'case') == 'case' and r.get('check') == 'FAIL':
                    errs.append({
                        'arm': arm, 'func': r['func'], 'N': int(r['N']), 'batch': int(r.get('batch', 1)),
                        'stage': 'numerical', 'returncode': 0, 'check': 'FAIL',
                        'err_a': r.get('err_a', ''), 'message': 'err_a >= 1e-9',
                    })

            drifts = compute_anchor_drift(arm, cid, rows)
            for d in drifts:
                if d['warn']:
                    print('[WARN] %s %s anchor drift %.2f%% (%s N=%d head=%.4fms tail=%.4fms)' % (
                        arm, cid, d['drift_pct'], d['func'], d['N'], d['head_ms'], d['tail_ms']), flush=True)

            tmp_csv = final_csv.with_suffix('.csv.tmp')
            with tmp_csv.open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=CHUNK_OUT_FIELDS)
                w.writeheader()
                for r in rows:
                    w.writerow({k: r.get(k, '') for k in CHUNK_OUT_FIELDS})
            tmp_csv.replace(final_csv)

            write_json_atomic(done_flag, {
                'chunk_id': cid,
                'input_items': len(ch_rows),
                'output_rows': len(rows),
                'errors': errs,
                'drifts': drifts,
            })

            all_rows.extend(rows)
            all_errors.extend(errs)
            all_drifts.extend(drifts)

            if (idx + 1) % 10 == 0 or (idx + 1) == len(chunks):
                elapsed = time.monotonic() - t0
                print('[%s] chunk %d/%d done (elapsed=%.1fs, rows=%d, errs=%d)' % (
                    arm, idx + 1, len(chunks), elapsed, len(all_rows), len(all_errors)), flush=True)

        rtc_cache_bytes = cache_path.stat().st_size if (cache_path and cache_path.exists()) else 0
    finally:
        if cache_path and cache_path.exists():
            try:
                cache_path.unlink()
            except OSError:
                pass

    elapsed_s = time.monotonic() - t0
    return {
        'rows': all_rows,
        'errors': all_errors,
        'drifts': all_drifts,
        'rtc_cache_bytes': rtc_cache_bytes,
        'elapsed_s': elapsed_s,
        'chunks': len(chunks),
    }


def run_v3_calibration_cases(cases, v3_bin, install_dir, lib_sha, run_dir, base_env):
    env_v3, _ = _arm_env(base_env, arm_name='v3cal', install_dir=install_dir, lib_sha=lib_sha, job_id='cal', use_rtc_cache=False)
    env_v3['FFT_TEST_ITERS'] = '30'
    v3_root = Path(run_dir) / 'v3_calibration'
    results = {}
    t0 = time.monotonic()
    for i, (fn, n, b) in enumerate(cases):
        case_dir = v3_root / ('%03d_%s_%d' % (i, fn, n))
        case_dir.mkdir(parents=True, exist_ok=True)
        e = env_v3.copy()
        e['FFT_TEST_OUT'] = str(case_dir)
        csv_p = case_dir / 'fft_test_1d.csv'
        chk_p = case_dir / 'fft_test_1d.check.csv'
        if not (csv_p.exists() and chk_p.exists()):
            for p in case_dir.iterdir():
                p.unlink()
            subprocess.check_call([str(v3_bin), str(n), '1', fn], env=e, stdout=subprocess.DEVNULL)
        with chk_p.open(newline='', encoding='utf-8') as f:
            chk_row = next(csv.DictReader(f))
        with csv_p.open(newline='', encoding='utf-8') as f:
            med_row = next(csv.DictReader(f))
        results[(fn, n, b)] = {
            'check': chk_row['check'],
            'err_a': chk_row['err_a'],
            'median_ms': float(med_row['tmedium_ms']),
        }
    return results, time.monotonic() - t0


def mode_calibrate(cfg, run_dir, base_env, job_id):
    cases = load_cases_from_config(cfg)
    off_arm = cfg['arms']['official']
    cand_arm = cfg['arms']['candidate']

    v4_bin = _compile_v4(Path(run_dir) / 'bin/fft_test_1d_chunked_v4', off_arm['install'], base_env)
    v3_bin = _compile_v3(Path(run_dir) / 'bin/fft_test_1d_v3', off_arm['install'], base_env)

    cand_v4 = run_arm_chunks(
        arm='candidate', cases=cases, binary_path=v4_bin,
        install_dir=cand_arm['install'], lib_sha=cand_arm['library_sha256'],
        job_id=job_id, run_dir=run_dir, check_mode='full', base_env=base_env,
        chunk_size=30, large_chunk_size=30,
    )

    off_sub = cases[::max(1, len(cases) // 15)][:15]
    off_v4 = run_arm_chunks(
        arm='official_selftest', cases=off_sub, binary_path=v4_bin,
        install_dir=off_arm['install'], lib_sha=off_arm['library_sha256'],
        job_id=job_id, run_dir=run_dir, check_mode='sampled', base_env=base_env,
        chunk_size=15, large_chunk_size=15,
    )
    selftest_dir = Path(run_dir) / 'archive_selftest'
    st_res = append_official_archive(
        selftest_dir, off_v4['rows'], source_run_id=cfg['run_id'], source_job_id=job_id,
        official_lib_sha=off_arm['library_sha256'], official_commit=OFFICIAL_COMMIT,
    )
    loaded_st = load_official_archive(selftest_dir, expected_lib_sha=off_arm['library_sha256'])
    archive_ok = (st_res['added_count'] == len(off_sub)) and (len(loaded_st) == len(off_sub))

    cand_v3, v3_elapsed = run_v3_calibration_cases(
        cases, v3_bin, cand_arm['install'], cand_arm['library_sha256'], run_dir, base_env
    )

    v4_case_map = {(r['func'], int(r['N']), int(r.get('batch', 1))): r
                   for r in cand_v4['rows'] if r.get('role', 'case') == 'case'}

    pairs = []
    ratios = []
    v4_pass = 0
    v3_pass = 0
    for fn, n, b in cases:
        r4 = v4_case_map.get((fn, n, b))
        r3 = cand_v3.get((fn, n, b))
        c4 = r4['check'] if r4 else 'MISSING'
        c3 = r3['check'] if r3 else 'MISSING'
        if c4 == 'PASS':
            v4_pass += 1
        if c3 == 'PASS':
            v3_pass += 1
        m4 = float(r4['median_ms']) if r4 else None
        m3 = float(r3['median_ms']) if r3 else None
        ratio = (m4 / m3) if (m4 and m3 and m3 > 0) else None
        if ratio is not None:
            ratios.append(ratio)
        pairs.append({
            'func': fn, 'N': n, 'batch': b,
            'v4_check': c4, 'v4_err_a': r4['err_a'] if r4 else '', 'v4_median_ms': m4,
            'v3_check': c3, 'v3_err_a': r3['err_a'] if r3 else '', 'v3_median_ms': m3,
            'v4_over_v3': ('%.6f' % ratio) if ratio else '',
        })

    pairs_csv = Path(run_dir) / 'calibration_pairs.csv'
    with pairs_csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['func', 'N', 'batch', 'v4_check', 'v4_err_a', 'v4_median_ms', 'v3_check', 'v3_err_a', 'v3_median_ms', 'v4_over_v3'])
        w.writeheader()
        w.writerows(pairs)

    gm_ratio = math.exp(sum(math.log(x) for x in ratios) / len(ratios)) if ratios else 0.0
    med_ratio = statistics.median(ratios) if ratios else 0.0
    max_drift = max((d['drift_pct'] for d in cand_v4['drifts']), default=0.0)
    off_ok_cnt = sum(1 for r in off_v4['rows'] if r.get('role') == 'case' and r.get('check') in ALLOWED_ARCHIVE_CHECKS)

    gate_checks = {
        'v4_cand_all_pass': (v4_pass == len(cases)) and (len(cand_v4['errors']) == 0),
        'v3_cand_all_pass': (v3_pass == len(cases)),
        'v4_off_all_ok': (off_ok_cnt == len(off_sub)) and (len(off_v4['errors']) == 0),
        'archive_selftest_ok': archive_ok,
        'cand_rtc_cache_nonzero': cand_v4['rtc_cache_bytes'] > 0,
        'off_rtc_cache_nonzero': off_v4['rtc_cache_bytes'] > 0,
        'geomean_ratio_within_5pct': 0.95 <= gm_ratio <= 1.05,
    }
    gate_pass = all(gate_checks.values())

    cal_summary = {
        'policy': POLICY,
        'run_id': cfg['run_id'],
        'job_id': job_id,
        'node': socket.gethostname(),
        'calibration_cases': len(cases),
        'v4_cand_pass': v4_pass,
        'v3_cand_pass': v3_pass,
        'v4_cand_elapsed_s': round(cand_v4['elapsed_s'], 2),
        'v3_cand_elapsed_s': round(v3_elapsed, 2),
        'speedup_harness_v3_over_v4': round(v3_elapsed / cand_v4['elapsed_s'], 2) if cand_v4['elapsed_s'] > 0 else 0,
        'v4_over_v3_geomean': round(gm_ratio, 6),
        'v4_over_v3_median': round(med_ratio, 6),
        'v4_over_v3_min': round(min(ratios), 6) if ratios else None,
        'v4_over_v3_max': round(max(ratios), 6) if ratios else None,
        'max_anchor_drift_pct': round(max_drift, 3),
        'cand_rtc_cache_bytes': cand_v4['rtc_cache_bytes'],
        'off_rtc_cache_bytes': off_v4['rtc_cache_bytes'],
        'gate_checks': gate_checks,
        'gate_pass': gate_pass,
    }
    write_json_atomic(Path(run_dir) / 'calibration_summary.json', cal_summary)
    print(json.dumps(cal_summary, indent=2, ensure_ascii=False), flush=True)
    if not gate_pass:
        raise SystemExit(1)


def mode_full(cfg, run_dir, base_env, job_id):
    cases = load_cases_from_config(cfg)
    off_arm = cfg['arms']['official']
    cand_arm = cfg['arms']['candidate']

    v4_bin = _compile_v4(Path(run_dir) / 'bin/fft_test_1d_chunked_v4', off_arm['install'], base_env)

    archive_dir = Path(cfg.get('official_archive_dir', OFFICIAL_ARCHIVE_DIR))
    archive_map = load_official_archive(archive_dir, expected_lib_sha=off_arm['library_sha256'])
    missing_off = missing_official_cases(cases, archive_map)
    print('[STAGE 1] Official archive existing=%d, requested=%d, missing=%d' % (
        len(archive_map), len(cases), len(missing_off)), flush=True)

    all_errors = []
    all_drifts = []
    off_stats = {'existing': len(archive_map), 'missing': len(missing_off), 'added': 0, 'elapsed_s': 0.0, 'rtc_cache_bytes': 0}

    if missing_off:
        off_res = run_arm_chunks(
            arm='official', cases=missing_off, binary_path=v4_bin,
            install_dir=off_arm['install'], lib_sha=off_arm['library_sha256'],
            job_id=job_id, run_dir=run_dir, check_mode='sampled', base_env=base_env,
        )
        all_errors.extend(off_res['errors'])
        all_drifts.extend(off_res['drifts'])
        app_res = append_official_archive(
            archive_dir, off_res['rows'],
            source_run_id=cfg['run_id'], source_job_id=job_id,
            official_lib_sha=off_arm['library_sha256'], official_commit=OFFICIAL_COMMIT,
        )
        archive_map = load_official_archive(archive_dir, expected_lib_sha=off_arm['library_sha256'])
        off_stats.update({
            'added': app_res['added_count'],
            'rejected': app_res['rejected_count'],
            'total_archive': app_res['total_count'],
            'elapsed_s': round(off_res['elapsed_s'], 2),
            'rtc_cache_bytes': off_res['rtc_cache_bytes'],
        })
        print('[STAGE 1 DONE] Appended %d official rows (total archive=%d) in %.1fs' % (
            app_res['added_count'], app_res['total_count'], off_res['elapsed_s']), flush=True)

    print('[STAGE 2] Measuring candidate (%d cases, full GPU check)...' % len(cases), flush=True)
    cand_res = run_arm_chunks(
        arm='candidate', cases=cases, binary_path=v4_bin,
        install_dir=cand_arm['install'], lib_sha=cand_arm['library_sha256'],
        job_id=job_id, run_dir=run_dir, check_mode='full', base_env=base_env,
    )
    all_errors.extend(cand_res['errors'])
    all_drifts.extend(cand_res['drifts'])

    summary = build_summary(
        run_dir,
        config=cfg,
        candidate_rows=cand_res['rows'],
        official_map=archive_map,
        errors=all_errors,
        anchor_drifts=all_drifts,
        extra_meta={
            'job_id': job_id,
            'node': socket.gethostname(),
            'official_archive': str(archive_dir),
            'official_stage': off_stats,
            'candidate_elapsed_s': round(cand_res['elapsed_s'], 2),
            'candidate_rtc_cache_bytes': cand_res['rtc_cache_bytes'],
            'candidate_chunks': cand_res['chunks'],
        },
    )
    print('[STAGE 3 DONE] Summary written: pass=%d fail=%d errors=%d' % (
        summary['candidate_pass_count'], summary['candidate_fail_count'], summary['total_errors_logged']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--mode', choices=('calibrate', 'full'), required=True)
    args = parser.parse_args()

    cfg_path = inside(args.config)
    cfg = validate_v4_config(json.loads(cfg_path.read_text(encoding='utf-8')))
    alloc = single_gpu_allocation(os.environ)
    job_id = os.environ['SLURM_JOB_ID']
    run_dir = inside(ROOT / 'experiments' / cfg['experiment'] / 'runs' / cfg['run_id'])
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(run_dir / 'preregistration.json', cfg)
    write_json_atomic(run_dir / 'allocation.json', {**alloc, 'job_id': job_id, 'node': socket.gethostname()})

    base_env = _clean_base_env()
    if args.mode == 'calibrate':
        mode_calibrate(cfg, run_dir, base_env, job_id)
    else:
        mode_full(cfg, run_dir, base_env, job_id)


if __name__ == '__main__':
    main()
