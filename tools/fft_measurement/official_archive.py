"""Append-only, SHA-locked official rocFFT 7.2.2 v4 benchmark archive manager."""
import csv
import datetime
import json
import math
from pathlib import Path

from common import OFFICIAL_COMMIT, OFFICIAL_SHA, require, sha
from v4_contract import (
    ARCHIVE_FIELDS,
    ITERS,
    POLICY,
    WARMUPS,
    parse_samples,
    write_json_atomic,
)

ALLOWED_ARCHIVE_CHECKS = ('PASS', 'SAMPLED_OK', 'SKIP')


def archive_paths(archive_dir):
    d = Path(archive_dir)
    return d / 'official_1d_v4_10_20.csv', d / 'manifest.json'


def load_official_archive(archive_dir, expected_lib_sha=OFFICIAL_SHA, expected_arch='gfx936'):
    """Load and verify the official static archive. Returns dict[(func, N, batch)] -> row."""
    csv_path, mf_path = archive_paths(archive_dir)
    if not csv_path.exists() and not mf_path.exists():
        return {}
    require(csv_path.exists() and mf_path.exists(), 'incomplete official archive: missing csv or manifest')

    mf = json.loads(mf_path.read_text(encoding='utf-8'))
    require(mf.get('policy') == POLICY, 'archive policy mismatch: ' + str(mf.get('policy')))
    require(mf.get('official_commit') == OFFICIAL_COMMIT, 'archive commit mismatch')
    require(mf.get('official_lib_sha256') == expected_lib_sha, 'archive library sha256 mismatch')
    require(mf.get('gpu_arch') == expected_arch, 'archive gpu_arch mismatch')
    require(mf.get('warmups') == WARMUPS and mf.get('iters') == ITERS, 'archive warmup/iters mismatch')
    require(sha(csv_path) == mf.get('csv_sha256'), 'archive CSV sha256 mismatch against manifest')

    out = {}
    with csv_path.open(newline='', encoding='utf-8') as f:
        r = csv.DictReader(f)
        for row in r:
            key = (row['func'], int(row['N']), int(row.get('batch', 1) or 1))
            require(key not in out, 'duplicate key in official archive: %s' % (key,))
            require(row.get('check') in ALLOWED_ARCHIVE_CHECKS, 'invalid check in official archive: %s' % row.get('check'))
            med = float(row['median_ms'])
            require(math.isfinite(med) and med > 0.0, 'invalid median_ms in official archive')
            parse_samples(row['samples_ms'])
            out[key] = row

    require(len(out) == int(mf.get('row_count', -1)), 'archive row_count mismatch')
    return out


def missing_official_cases(requested_cases, archive_map):
    """Return sorted missing (func, N, batch) tuples not yet in archive_map."""
    missing = []
    seen = set()
    for fn, n, b in requested_cases:
        key = (fn, int(n), int(b))
        if key not in archive_map and key not in seen:
            seen.add(key)
            missing.append(key)
    missing.sort(key=lambda x: (x[1], x[0], x[2]))
    return missing


def append_official_archive(archive_dir, new_rows, *, source_run_id, source_job_id,
                            official_lib_sha=OFFICIAL_SHA, official_commit=OFFICIAL_COMMIT,
                            gpu_arch='gfx936', extra_meta=None):
    """Validate and atomically append non-duplicate healthy rows to official archive."""
    d = Path(archive_dir)
    d.mkdir(parents=True, exist_ok=True)
    csv_path, mf_path = archive_paths(d)
    existing = load_official_archive(d, expected_lib_sha=official_lib_sha, expected_arch=gpu_arch)

    added = 0
    skipped_existing = 0
    rejected = 0
    combined = dict(existing)

    for r in new_rows:
        if r.get('role', 'case') != 'case':
            continue
        chk = r.get('check', '')
        if chk not in ALLOWED_ARCHIVE_CHECKS:
            rejected += 1
            continue
        try:
            med = float(r['median_ms'])
            if not (math.isfinite(med) and med > 0.0):
                rejected += 1
                continue
            parse_samples(r['samples_ms'])
            key = (r['func'], int(r['N']), int(r.get('batch', 1) or 1))
        except Exception:
            rejected += 1
            continue

        if key in combined:
            skipped_existing += 1
            continue

        rec = {k: r.get(k, '') for k in ARCHIVE_FIELDS}
        rec['source_run_id'] = r.get('source_run_id') or source_run_id
        rec['source_job_id'] = str(r.get('source_job_id') or source_job_id)
        combined[key] = rec
        added += 1

    sorted_keys = sorted(combined.keys(), key=lambda k: (k[1], k[0], k[2]))
    tmp_csv = csv_path.with_suffix('.csv.tmp')
    with tmp_csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=ARCHIVE_FIELDS)
        w.writeheader()
        for k in sorted_keys:
            w.writerow(combined[k])
    tmp_csv.replace(csv_path)

    csv_digest = sha(csv_path)
    prev_history = []
    if mf_path.exists():
        try:
            prev_history = json.loads(mf_path.read_text(encoding='utf-8')).get('append_history', [])
        except Exception:
            prev_history = []
    prev_history.append({
        'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'source_run_id': source_run_id,
        'source_job_id': str(source_job_id),
        'added': added,
        'skipped_existing': skipped_existing,
        'rejected': rejected,
        'total_after': len(sorted_keys),
    })

    manifest = {
        'schema_version': 1,
        'policy': POLICY,
        'official_commit': official_commit,
        'official_lib_sha256': official_lib_sha,
        'gpu_arch': gpu_arch,
        'warmups': WARMUPS,
        'iters': ITERS,
        'row_count': len(sorted_keys),
        'csv_file': csv_path.name,
        'csv_sha256': csv_digest,
        'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'append_history': prev_history,
    }
    if extra_meta:
        manifest.update(extra_meta)
    write_json_atomic(mf_path, manifest)

    return {
        'existing_count': len(existing),
        'added_count': added,
        'skipped_existing_count': skipped_existing,
        'rejected_count': rejected,
        'total_count': len(sorted_keys),
        'csv_sha256': csv_digest,
    }
