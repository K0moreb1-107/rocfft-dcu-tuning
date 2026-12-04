"""Unit tests for v4 chunked measurement contract, official archive, and crash isolation."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import OFFICIAL_COMMIT, OFFICIAL_SHA
from official_archive import append_official_archive, load_official_archive, missing_official_cases
from run_chunked_v4 import run_chunk_with_isolation
from summarize_v4 import build_summary
from v4_contract import ITERS, POLICY, WARMUPS, build_chunks, compute_anchor_drift


def _make_row(func, n, med, *, role='case', check='PASS', err_a='1e-13'):
    samples = [med] * ITERS
    return {
        'func': func,
        'N': str(n),
        'batch': '1',
        'role': role,
        'is_warmup': '1',
        'warmup': str(WARMUPS),
        'iters': str(ITERS),
        'plan_ms': '0.5',
        'first_ms': str(med * 1.2),
        'min_ms': str(med),
        'mean_ms': str(med),
        'median_ms': str(med),
        'max_ms': str(med),
        'p25_ms': str(med),
        'p75_ms': str(med),
        'stddev_ms': '0.0',
        'spread': '0.0',
        'check': check,
        'err_a': err_a,
        'samples_ms': json.dumps(samples),
    }


class TestV4Contract(unittest.TestCase):
    def test_official_archive_append_no_overwrite_and_reject_fail(self):
        with tempfile.TemporaryDirectory() as td:
            adir = Path(td) / 'official'
            r1 = _make_row('d2z_1d', 65536, 0.025, check='SAMPLED_OK')
            r2 = _make_row('z2d_1d', 65536, 0.027, check='FAIL', err_a='1e-3')
            r_anchor = _make_row('d2z_1d', 65536, 0.025, role='anchor_head')

            res1 = append_official_archive(adir, [r_anchor, r1, r2], source_run_id='R1', source_job_id='101')
            self.assertEqual(res1['added_count'], 1)
            self.assertEqual(res1['rejected_count'], 1)

            loaded = load_official_archive(adir)
            self.assertEqual(set(loaded.keys()), {('d2z_1d', 65536, 1)})
            self.assertEqual(float(loaded[('d2z_1d', 65536, 1)]['median_ms']), 0.025)

            # Second append must NOT overwrite existing key and must add missing key only.
            r1_dup = _make_row('d2z_1d', 65536, 9.999, check='PASS')
            r3 = _make_row('z2d_1d', 65536, 0.026, check='SKIP')
            res2 = append_official_archive(adir, [r1_dup, r3], source_run_id='R2', source_job_id='102')
            self.assertEqual(res2['added_count'], 1)
            self.assertEqual(res2['skipped_existing_count'], 1)

            loaded2 = load_official_archive(adir)
            self.assertEqual(len(loaded2), 2)
            self.assertEqual(float(loaded2[('d2z_1d', 65536, 1)]['median_ms']), 0.025)

            miss = missing_official_cases([('d2z_1d', 65536, 1), ('z2d_1d', 65536, 1), ('z2z_1d', 65536, 1)], loaded2)
            self.assertEqual(miss, [('z2z_1d', 65536, 1)])

    def test_binary_crash_isolation_and_flushed_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td)
            # Chunk with 1 anchor_head + 4 cases + 1 anchor_tail; case (z2d_1d, 77777, 1) crashes!
            rows = [
                ('d2z_1d', 65536, 1, 'anchor_head'),
                ('d2z_1d', 70001, 1, 'case'),
                ('z2d_1d', 77777, 1, 'case'),
                ('z2z_1d', 80001, 1, 'case'),
                ('d2z_1d', 90001, 1, 'case'),
                ('d2z_1d', 65536, 1, 'anchor_tail'),
            ]

            def mock_runner(in_csv, out_csv, check_mode):
                with in_csv.open(newline='', encoding='utf-8') as f:
                    items = list(csv.DictReader(f))
                written = []
                for it in items:
                    fn, n, role = it['func'], int(it['N']), it['role']
                    if fn == 'z2d_1d' and n == 77777:
                        # Flush rows processed before crash and fail with non-zero rc
                        with out_csv.open('w', newline='', encoding='utf-8') as out_f:
                            w = csv.DictWriter(out_f, fieldnames=list(written[0].keys()) if written else ['func'])
                            if written:
                                w.writeheader()
                                w.writerows(written)
                        return 2, '[FATAL] simulated crash on 77777'
                    written.append(_make_row(fn, n, 0.05, role=role))
                with out_csv.open('w', newline='', encoding='utf-8') as out_f:
                    w = csv.DictWriter(out_f, fieldnames=list(written[0].keys()))
                    w.writeheader()
                    w.writerows(written)
                return 0, ''

            out_rows, errs = run_chunk_with_isolation(
                mock_runner, arm='candidate', chunk_id='chunk_0000',
                rows=rows, work_dir=wdir, check_mode='full'
            )
            recovered_cases = {(r['func'], int(r['N'])) for r in out_rows if r['role'] == 'case'}
            self.assertEqual(recovered_cases, {('d2z_1d', 70001), ('z2z_1d', 80001), ('d2z_1d', 90001)})
            self.assertEqual(len(errs), 1)
            self.assertEqual((errs[0]['func'], errs[0]['N'], errs[0]['stage']), ('z2d_1d', 77777, 'crash'))

    def test_anchor_drift_and_summary(self):
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            a8 = rdir / 'a800.csv'
            with a8.open('w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(['func', 'N', 'batch', 'median_ms'])
                w.writerow(['d2z_1d', '65537', '1', '0.040'])

            drifts = compute_anchor_drift('candidate', 'chunk_0000', [
                _make_row('d2z_1d', 65536, 0.020, role='anchor_head'),
                _make_row('d2z_1d', 65536, 0.022, role='anchor_tail'),
            ])
            self.assertEqual(drifts[0]['warn'], 1)

            c_rows = [
                _make_row('d2z_1d', 65537, 0.032, check='PASS'),
                _make_row('z2d_1d', 65539, 0.090, check='FAIL', err_a='1e-4'),
            ]
            off_map = {('d2z_1d', 65537, 1): _make_row('d2z_1d', 65537, 0.064, check='SKIP')}
            cfg = {'experiment': 'EXP-999', 'run_id': 'EXP-999-test'}
            summ = build_summary(rdir, config=cfg, candidate_rows=c_rows, official_map=off_map,
                                 errors=[{'arm': 'candidate', 'func': 'z2d_1d', 'N': 65539, 'batch': 1, 'stage': 'numerical', 'returncode': 0, 'check': 'FAIL', 'err_a': '1e-4', 'message': 'err_a >= 1e-9'}],
                                 anchor_drifts=drifts, a800_csv=a8)
            self.assertEqual(summ['candidate_pass_count'], 1)
            self.assertEqual(summ['candidate_fail_count'], 1)
            self.assertEqual(summ['overall']['speedup_official_geomean'], 2.0)
            self.assertEqual(summ['overall']['a800_perf_geomean_pct'], 125.0)
            self.assertEqual(summ['anchor_warn_count'], 1)

    def test_build_chunks_splits_large(self):
        cases = [('d2z_1d', 65536 + i, 1) for i in range(250)] + [('z2z_1d', 8388608 + i, 1) for i in range(120)]
        chunks = build_chunks(cases, chunk_size=200, large_chunk_size=100)
        # 2 normal chunks (200, 50) + 2 large chunks (100, 20)
        self.assertEqual(len(chunks), 4)
        case_counts = [sum(1 for r in ch if r[3] == 'case') for ch in chunks]
        self.assertEqual(case_counts, [200, 50, 100, 20])


if __name__ == '__main__':
    unittest.main()
