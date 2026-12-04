"""v4 measurement aggregation against official archive and rebuilt A800 summary."""
import csv
import math
import statistics
from pathlib import Path

from v4_contract import A800_SUMMARY_CSV, ANCHOR_FIELDS, ERROR_FIELDS, POLICY, write_json_atomic

COMPARISON_FIELDS = [
    'func', 'N', 'batch', 'parity', 'octave', 'check', 'err_a',
    'official_median_ms', 'official_min_ms',
    'candidate_median_ms', 'candidate_min_ms', 'candidate_mean_ms',
    'candidate_p25_ms', 'candidate_p75_ms', 'candidate_spread',
    'speedup_official_median',
    'a800_median_ms', 'a800_performance_median_percent',
    'candidate_samples_ms',
]


def load_a800_medians(a800_csv=A800_SUMMARY_CSV):
    p = Path(a800_csv)
    if not p.exists():
        return {}
    out = {}
    with p.open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            out[(r['func'], int(r['N']), int(r.get('batch', 1) or 1))] = float(r['median_ms'])
    return out


def _gmean(vals):
    if not vals:
        return None
    return math.exp(sum(math.log(x) for x in vals) / len(vals))


def _summarize_group(rows):
    if not rows:
        return {'count': 0}
    sp = [float(r['speedup_official_median']) for r in rows if r.get('speedup_official_median')]
    a8 = [float(r['a800_performance_median_percent']) for r in rows if r.get('a800_performance_median_percent')]
    out = {'count': len(rows)}
    if sp:
        out.update({
            'official_matched': len(sp),
            'speedup_official_geomean': round(_gmean(sp), 6),
            'speedup_official_median': round(statistics.median(sp), 6),
            'speedup_official_min': round(min(sp), 6),
            'speedup_official_max': round(max(sp), 6),
            'wins_vs_official': sum(1 for x in sp if x > 1.0),
        })
    if a8:
        out.update({
            'a800_matched': len(a8),
            'a800_perf_geomean_pct': round(_gmean(a8), 4),
            'a800_perf_median_pct': round(statistics.median(a8), 4),
            'a800_perf_min_pct': round(min(a8), 4),
            'a800_perf_max_pct': round(max(a8), 4),
            'a800_ge100_count': sum(1 for x in a8 if x >= 100.0),
            'a800_lt75_count': sum(1 for x in a8 if x < 75.0),
        })
    return out


def build_summary(run_dir, *, config, candidate_rows, official_map, errors, anchor_drifts,
                  a800_csv=A800_SUMMARY_CSV, extra_meta=None):
    run_dir = Path(run_dir)
    a800_map = load_a800_medians(a800_csv)

    cand_cases = [r for r in candidate_rows if r.get('role', 'case') == 'case']
    cand_cases.sort(key=lambda r: (int(r['N']), r['func'], int(r.get('batch', 1) or 1)))

    comp_rows = []
    pass_rows = []
    fail_rows = []
    seen_keys = set()

    for r in cand_cases:
        fn = r['func']
        n = int(r['N'])
        b = int(r.get('batch', 1) or 1)
        key = (fn, n, b)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        chk = r.get('check', 'FAIL')
        parity = 'odd' if (n % 2 == 1) else 'even'
        octave = '2^%d..2^%d' % (int(math.floor(math.log2(n))), int(math.floor(math.log2(n))) + 1)

        c_med = float(r['median_ms'])
        off = official_map.get(key)
        off_med = float(off['median_ms']) if off else None
        off_min = float(off['min_ms']) if off else None
        a8_med = a800_map.get(key)

        is_healthy = (chk in ('PASS', 'SAMPLED_OK', 'SKIP')) and math.isfinite(c_med) and c_med > 0.0
        sp_off = (off_med / c_med) if (is_healthy and off_med and off_med > 0.0) else None
        a8_perf = (a8_med / c_med * 100.0) if (is_healthy and a8_med and a8_med > 0.0) else None

        rec = {
            'func': fn,
            'N': n,
            'batch': b,
            'parity': parity,
            'octave': octave,
            'check': chk,
            'err_a': r.get('err_a', ''),
            'official_median_ms': ('%.9f' % off_med) if off_med is not None else '',
            'official_min_ms': ('%.9f' % off_min) if off_min is not None else '',
            'candidate_median_ms': '%.9f' % c_med,
            'candidate_min_ms': r.get('min_ms', ''),
            'candidate_mean_ms': r.get('mean_ms', ''),
            'candidate_p25_ms': r.get('p25_ms', ''),
            'candidate_p75_ms': r.get('p75_ms', ''),
            'candidate_spread': r.get('spread', ''),
            'speedup_official_median': ('%.6f' % sp_off) if sp_off is not None else '',
            'a800_median_ms': ('%.9f' % a8_med) if a8_med is not None else '',
            'a800_performance_median_percent': ('%.4f' % a8_perf) if a8_perf is not None else '',
            'candidate_samples_ms': r.get('samples_ms', ''),
        }
        comp_rows.append(rec)
        if is_healthy:
            pass_rows.append(rec)
        else:
            fail_rows.append(rec)

    comp_path = run_dir / 'comparison.csv'
    tmp_comp = comp_path.with_suffix('.csv.tmp')
    with tmp_comp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COMPARISON_FIELDS)
        w.writeheader()
        for row in comp_rows:
            w.writerow(row)
    tmp_comp.replace(comp_path)

    err_path = run_dir / 'errors.csv'
    tmp_err = err_path.with_suffix('.csv.tmp')
    with tmp_err.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=ERROR_FIELDS)
        w.writeheader()
        for er in errors:
            w.writerow({k: er.get(k, '') for k in ERROR_FIELDS})
    tmp_err.replace(err_path)

    anc_path = run_dir / 'anchor_drift.csv'
    tmp_anc = anc_path.with_suffix('.csv.tmp')
    with tmp_anc.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=ANCHOR_FIELDS)
        w.writeheader()
        for ad in anchor_drifts:
            w.writerow({k: ad.get(k, '') for k in ANCHOR_FIELDS})
    tmp_anc.replace(anc_path)

    by_func = {}
    for fn in sorted(set(r['func'] for r in pass_rows)):
        by_func[fn] = _summarize_group([r for r in pass_rows if r['func'] == fn])

    by_parity = {}
    for par in ('even', 'odd'):
        sub = [r for r in pass_rows if r['parity'] == par]
        if sub:
            by_parity[par] = _summarize_group(sub)

    by_func_parity = {}
    for fn in sorted(set(r['func'] for r in pass_rows)):
        for par in ('even', 'odd'):
            sub = [r for r in pass_rows if r['func'] == fn and r['parity'] == par]
            if sub:
                by_func_parity[fn + '_' + par] = _summarize_group(sub)

    by_octave = {}
    for octv in sorted(set(r['octave'] for r in pass_rows)):
        by_octave[octv] = _summarize_group([r for r in pass_rows if r['octave'] == octv])

    crash_count = sum(1 for e in errors if e.get('stage') == 'crash')
    fail_err_count = sum(1 for e in errors if e.get('stage') != 'crash')
    warn_anchors = [a for a in anchor_drifts if int(a.get('warn', 0)) != 0]

    summary = {
        'policy': POLICY,
        'experiment': config['experiment'],
        'run_id': config['run_id'],
        'candidate_pass_count': len(pass_rows),
        'candidate_fail_count': len(fail_rows),
        'total_errors_logged': len(errors),
        'crash_errors': crash_count,
        'numerical_fail_errors': fail_err_count,
        'anchor_measurements': len(anchor_drifts),
        'anchor_warn_count': len(warn_anchors),
        'overall': _summarize_group(pass_rows),
        'by_func': by_func,
        'by_parity': by_parity,
        'by_func_parity': by_func_parity,
        'by_octave': by_octave,
        'comparison_csv': str(comp_path),
        'errors_csv': str(err_path),
        'anchor_drift_csv': str(anc_path),
    }
    if extra_meta:
        summary.update(extra_meta)
    write_json_atomic(run_dir / 'summary.json', summary)
    return summary
