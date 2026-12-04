"""v4 chunked persistent-process measurement contract; legacy v1/v2/v3 stay frozen."""
import csv
import hashlib
import json
import math
import random
import re
import statistics
from pathlib import Path

from common import FUNCS, OFFICIAL_COMMIT, OFFICIAL_SHA, ROOT, inside, require, sha, single_gpu_allocation

POLICY = 'FFT-event-cufft261201-chunked-v4'
SOURCE_NAME = 'fft_test_1d_chunked_v4.cpp'
WARMUPS = 10
ITERS = 20
CHECK_TOL = 1e-9

DEFAULT_CHUNK_SIZE = 200
LARGE_N_THRESHOLD = 4194304
LARGE_CHUNK_SIZE = 100
ANCHOR_CASES = (
    ('d2z_1d', 65536, 1),
    ('z2z_1d', 2097152, 1),
)
ANCHOR_DRIFT_WARN_PCT = 3.0

OFFICIAL_ARCHIVE_DIR = ROOT / 'results/reference/official_rocm722/gfx936'
OFFICIAL_ARCHIVE_CSV = OFFICIAL_ARCHIVE_DIR / 'official_1d_v4_10_20.csv'
OFFICIAL_ARCHIVE_MANIFEST = OFFICIAL_ARCHIVE_DIR / 'manifest.json'
A800_SUMMARY_CSV = ROOT / 'results/reference/a100/test_fft_261201/a800_summary.csv'

CHUNK_OUT_FIELDS = [
    'func', 'N', 'batch', 'role', 'is_warmup', 'warmup', 'iters',
    'plan_ms', 'first_ms', 'min_ms', 'mean_ms', 'median_ms', 'max_ms',
    'p25_ms', 'p75_ms', 'stddev_ms', 'spread', 'check', 'err_a', 'samples_ms',
]

ARCHIVE_FIELDS = [
    'func', 'N', 'batch', 'is_warmup', 'warmup', 'iters',
    'plan_ms', 'first_ms', 'min_ms', 'mean_ms', 'median_ms', 'max_ms',
    'p25_ms', 'p75_ms', 'stddev_ms', 'spread', 'check', 'err_a', 'samples_ms',
    'source_run_id', 'source_job_id',
]

ERROR_FIELDS = [
    'arm', 'func', 'N', 'batch', 'stage', 'returncode', 'check', 'err_a', 'message',
]

ANCHOR_FIELDS = [
    'arm', 'chunk_id', 'func', 'N', 'batch', 'head_ms', 'tail_ms', 'drift_pct', 'warn',
]


def write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def parse_samples(text):
    vals = json.loads(text)
    require(isinstance(vals, list) and len(vals) == ITERS, 'expected %d samples, got %s' % (ITERS, len(vals) if isinstance(vals, list) else type(vals)))
    out = [float(x) for x in vals]
    require(all(math.isfinite(x) and x > 0.0 for x in out), 'non-positive or non-finite sample')
    return out


def percentile_linear(sorted_vals, q):
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_sample_stats(samples):
    s = sorted(float(x) for x in samples)
    mn = s[0]
    mx = s[-1]
    mean = sum(s) / len(s)
    med = percentile_linear(s, 0.5)
    p25 = percentile_linear(s, 0.25)
    p75 = percentile_linear(s, 0.75)
    var = sum((x - mean) ** 2 for x in s) / len(s)
    return {
        'min_ms': mn,
        'mean_ms': mean,
        'median_ms': med,
        'max_ms': mx,
        'p25_ms': p25,
        'p75_ms': p75,
        'stddev_ms': math.sqrt(var),
        'spread': (mx - mn) / mn if mn > 0.0 else 0.0,
    }


def load_cases_from_config(m):
    """Load deduplicated deterministic (func, N, batch) tuples from config."""
    seen = set()
    out = []
    if 'cases_source' in m:
        src = inside(ROOT / m['cases_source'] if not Path(m['cases_source']).is_absolute() else Path(m['cases_source']))
        if m.get('cases_source_sha256'):
            require(sha(src) == m['cases_source_sha256'], 'cases_source sha256 mismatch: ' + str(src))
        with src.open(newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                fn = r['func'].strip()
                n = int(r['N'])
                b = int(r.get('batch', 1) or 1)
                require(fn in FUNCS, 'unknown func: ' + fn)
                require(0 < n <= 2147483647, 'invalid N: %s' % n)
                key = (fn, n, b)
                if key not in seen:
                    seen.add(key)
                    out.append(key)
    else:
        items = m.get('cases', [])
        require(isinstance(items, list) and len(items) > 0, 'cases or cases_source required')
        for item in items:
            fn = item['func'].strip()
            n = int(item['N'])
            b = int(item.get('batch', 1) or 1)
            require(fn in FUNCS, 'unknown func: ' + fn)
            require(0 < n <= 2147483647, 'invalid N: %s' % n)
            key = (fn, n, b)
            if key not in seen:
                seen.add(key)
                out.append(key)
    out.sort(key=lambda x: (x[1], x[0], x[2]))
    return out


def build_chunks(case_list, *, seed=20261203, chunk_size=DEFAULT_CHUNK_SIZE,
                 large_threshold=LARGE_N_THRESHOLD, large_chunk_size=LARGE_CHUNK_SIZE,
                 anchors=ANCHOR_CASES):
    """Partition cases into deterministic shuffled chunks with head/tail drift anchors."""
    normal = [c for c in case_list if c[1] < large_threshold]
    large = [c for c in case_list if c[1] >= large_threshold]
    rng = random.Random(seed)
    rng.shuffle(normal)
    rng.shuffle(large)

    chunks = []
    for arr, cs in ((normal, chunk_size), (large, large_chunk_size)):
        for off in range(0, len(arr), cs):
            body = arr[off:off + cs]
            rows = []
            for fn, n, b in anchors:
                rows.append((fn, n, b, 'anchor_head'))
            for fn, n, b in body:
                rows.append((fn, n, b, 'case'))
            for fn, n, b in anchors:
                rows.append((fn, n, b, 'anchor_tail'))
            chunks.append(rows)
    return chunks


def compute_anchor_drift(arm, chunk_id, chunk_rows, warn_pct=ANCHOR_DRIFT_WARN_PCT):
    heads = {}
    tails = {}
    for r in chunk_rows:
        role = r.get('role', 'case')
        key = (r['func'], int(r['N']), int(r.get('batch', 1)))
        if role == 'anchor_head':
            heads[key] = float(r['median_ms'])
        elif role == 'anchor_tail':
            tails[key] = float(r['median_ms'])
    out = []
    for key, h in sorted(heads.items()):
        if key not in tails:
            continue
        t = tails[key]
        drift = abs(t - h) / h * 100.0 if h > 0.0 else 0.0
        out.append({
            'arm': arm,
            'chunk_id': chunk_id,
            'func': key[0],
            'N': key[1],
            'batch': key[2],
            'head_ms': h,
            'tail_ms': t,
            'drift_pct': drift,
            'warn': 1 if drift > warn_pct else 0,
        })
    return out


def validate_v4_config(m):
    require(m.get('policy') == POLICY, 'wrong policy: expected ' + POLICY)
    require(re.fullmatch(r'EXP-\d{3,}', m.get('experiment', '')) is not None, 'valid experiment required')
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', m.get('run_id', '')) is not None, 'invalid run_id')
    require(m.get('gpu_arch') == 'gfx936', 'gpu_arch must be gfx936')
    require(m.get('timing_warmups', WARMUPS) == WARMUPS, 'timing_warmups must be %d' % WARMUPS)
    require(m.get('event_iterations', ITERS) == ITERS, 'event_iterations must be %d' % ITERS)
    arms = m.get('arms', {})
    require('candidate' in arms and 'official' in arms, 'official and candidate arms required')
    for arm_name in ('official', 'candidate'):
        a = arms[arm_name]
        inside(a['install'])
        require(re.fullmatch(r'[0-9a-f]{64}', a.get('library_sha256', '')) is not None, arm_name + ': invalid library_sha256')
    require(arms['official']['library_sha256'] == OFFICIAL_SHA, 'official library_sha256 mismatch')
    if arms['official'].get('source_commit'):
        require(arms['official']['source_commit'] == OFFICIAL_COMMIT, 'official source_commit mismatch')
    return m
