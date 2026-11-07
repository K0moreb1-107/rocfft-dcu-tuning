"""Count default TRTRT sizes and select held-out validation cases for EXP134.

Use the retained build's generated double-precision function pool. This is a
host-side model of the default planner, not a count of successful GPU runs.
"""
import csv
import functools
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path('/public/home/zhangkewei/zr')
EXP = ROOT / 'experiments/EXP-134'
REC = EXP / 'records/coverage-supplement-20261107'
SRC = ROOT / 'rocm-libraries-rocm-7.2.2/projects/rocfft/library/src'
BUILD = EXP / 'runs/EXP-134-trtrt-io-phase-build-20261106/build-provenance.json'
VAL = EXP / 'runs/EXP-134-trtrt-125-validate-20261106/trtrt-real-validation.json'
PRIMES = (2, 3, 5, 7, 11, 13, 17)
LOW, HIGH = 65536, 2**24
SCOPE = 'One-dimensional, double precision, batch 1, out-of-place, contiguous, zero offsets, interleaved half spectrum, default plans, gfx936 wave64/64KiB LDS; no solution override.'


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def sizes(hi):
    out = []

    def visit(i, n):
        if i == len(PRIMES):
            if n >= LOW:
                out.append(n)
            return
        while n <= hi:
            visit(i+1, n)
            n *= PRIMES[i]

    # Start with one factor of 2, then enumerate all remaining exponents.
    visit(0, 2)
    assert len(set(out)) == len(out)
    return sorted(out)


def read_pool(files):
    ctor = re.compile(
        r'^kernel = FFTKernel\((true|false), \{([\d,]+)\}, (\d+), (\d+), '
        r'\{(\d+),(\d+)\}, (true|false), (true|false), (true|false), '
        r'CS_NONE, 0, 0, \{\}, \{\}\);')
    entry = re.compile(
        r'^insert_default_entry\(FMKey\((\d+), 0, rocfft_precision_double, '
        r'(CS_KERNEL_STOCKHAM(?:_BLOCK_[A-Z]+)?), (\w+), '
        r'kernel\.get_kernel_config\(\)\), kernel, .*?, (\d+)\);')
    ordinary, sbcc, sbrc = {}, set(), set()
    for path in files:
        lines = path.read_text().splitlines()
        for a, z in zip(lines, lines[1:]):
            hit = entry.match(z)
            if not hit or int(hit[4]) > 65536:
                continue
            n, scheme, align, lds = int(hit[1]), hit[2], hit[3], int(hit[4])
            if scheme == 'CS_KERNEL_STOCKHAM' and align == 'NONE':
                k = ctor.match(a)
                assert k, (path, a, z)
                if n not in ordinary or ordinary[n]['lds'] < lds:
                    ordinary[n] = dict(tpb=int(k[3]), wgs=int(k[4]), tpt=int(k[5]),
                                       factors=list(map(int, k[2].split(','))), lds=lds,
                                       half_lds=k[7]=='true', direct=k[8]=='true')
            elif scheme == 'CS_KERNEL_STOCKHAM_BLOCK_CC':
                sbcc.add(n)
            elif scheme == 'CS_KERNEL_STOCKHAM_BLOCK_RC' and align == 'TILE_ALIGNED':
                sbrc.add(n)
    assert len(ordinary) == 455 and max(ordinary) == 4096
    return ordinary, sbcc, sbrc


def parse_map(text, name):
    block = text.split('NodeFactory::map1DLength'+name+' = {', 1)[1].split('\n};', 1)[0]
    return {int(a): int(b) for a, b in re.findall(r'\{(\d+),\s*(\d+)\}', block)}


def main():
    build, val = load(BUILD), load(VAL)
    arm = build['arm']
    assert build['complete'] and val['complete'] and not val['failures']
    assert arm['library_sha256'] == val['library_sha256']
    assert sha(Path(arm['install'])/'lib/librocfft.so.0.1') == arm['library_sha256']
    assert build['plan']['profile']['ROCFFT_TRTRT_REAL_FUSION'] == 'ON'
    pool_files = sorted((Path(build['plan']['paths']['build'])/'library/src/device').glob('function_pool_init_*.cpp'))
    ordinary, sbcc, sbrc = read_pool(pool_files)
    factory = SRC/'node_factory.cpp'
    text = re.sub(r'/\*.*?\*/|//[^\n]*', '', factory.read_text(), flags=re.S)
    cc_map, tr_map = parse_map(text, 'Double'), parse_map(text, 'TRTRT')
    assert len(cc_map) == 222
    assert all(n % l == 0 and l in sbcc and n//l in sbrc for n,l in cc_map.items())
    lengths = sorted(ordinary, reverse=True)
    max_pow2 = max(n for n in lengths if n & (n-1) == 0)

    def find_factor(n, both):
        floor = math.isqrt(n)
        start = next((i for i, x in enumerate(lengths) if x <= floor), len(lengths)-1)
        if lengths[start]**2 < n and start > 0:
            start -= 1
        return next((x for x in lengths[start:] if n % x == 0 and
                     (not both or n//x in ordinary)), 0)

    @functools.lru_cache(maxsize=None)
    def plan(n):
        if n in ordinary:
            return ('stockham', n, 1)
        if n in cc_map:
            return ('CC', cc_map[n], n//cc_map[n])
        if n & (n-1) == 0:
            assert n > 524288, n
            L = n//max_pow2 if n > max_pow2**2 else 1 << ((n.bit_length()-1)//2)
        elif n in tr_map:
            L = tr_map[n]
        else:
            L = find_factor(n, True)
            if L and n in [32256, 43008]:
                L = n//L
            if not L:
                R = find_factor(n, False)
                assert R > 1, n
                L = n//R
        assert 1 < L < n and n % L == 0 and n//L in ordinary, (n, L)
        return ('TRTRT', L, n//L)

    def first_chain(n):
        scheme, L, _ = plan(n)
        if scheme == 'TRTRT':
            return [scheme, *first_chain(L)]
        return [scheme]

    def geometry(n, L, R):
        left, right = ordinary.get(L), ordinary[R]
        tr = bool(left and left['tpb'] >= 4)
        rt = right['tpb'] >= 4
        rec = left is None
        return dict(N=n, L=L, R=R, merge_tr=tr, merge_rt=rt, recursive_first=rec,
                    structure='TRTRT-recursive-R1' if rec else f'TRTRT-TR{int(tr)}-RT{int(rt)}',
                    first_tpb=left['tpb'] if left else None, last_tpb=right['tpb'],
                    first_chain=first_chain(L))

    population = []
    counts = Counter()
    for n in sizes(2*HIGH):
        scheme,L,R = plan(n//2)
        if n <= HIGH:
            counts[scheme] += 1
        if scheme == 'TRTRT':
            population.append(geometry(n,L,R))
    candidates = [g for g in population if g['N'] <= HIGH]
    by_N = {g['N']:g for g in candidates}
    assert sum(counts.values()) == 11045 and len(by_N) == 10851, counts

    old_dispatch = val['dispatch']
    validated = {(x['N'],x['func']) for x in old_dispatch}
    old_N = {n for n,_ in validated}
    assert len(old_N) == 125 and len(validated) == len(old_dispatch) == len(val['numerical']) == 250
    assert {(x['N'],x['func']) for x in val['numerical']} == validated
    assert all(x['check']['check'] == 'PASS' for x in val['numerical'])

    def actual_chain(node):
        tag = {'CS_KERNEL_STOCKHAM':'stockham','CS_L1D_CC':'CC',
               'CS_L1D_TRTRT':'TRTRT'}[node['scheme']]
        if tag == 'TRTRT':
            first = next(c for c in node['children'] if c['scheme'] != 'CS_KERNEL_TRANSPOSE')
            return [tag,*actual_chain(first)]
        return [tag]

    for item in old_dispatch:
        prediction = by_N[item['N']]
        actual = item['geometry']
        assert item['mode'] == 'trtrt' and actual == item['reference_geometry']
        for key in ['L','R','merge_tr','merge_rt','recursive_first']:
            assert actual[key] == prediction[key], (item['N'], key)
        if not actual['recursive_first']:
            assert actual['first']['trans_per_block'] == [prediction['first_tpb']]
        assert actual_chain(actual['first']) == prediction['first_chain'], (item['N'],actual['first'])
        assert actual['last']['trans_per_block'] == [prediction['last_tpb']]
    assert max(float(x['check']['err_a']) for x in val['numerical']) < 1e-9

    def features(row):
        family = row['structure']
        out = {(family, 'first_tpb', str(row['first_tpb'])),
               (family, 'last_tpb', str(row['last_tpb']))}
        if row['recursive_first']:
            out.add(('recursive', 'first_chain_and_outer_RT',
                     '+'.join(row['first_chain']) + f"/RT={int(row['merge_rt'])}"))
        return out

    # Complete the missing block-size and reachable recursion combinations.
    tested_features = set().union(*(features(by_N[n]) for n in old_N))
    total_features = set().union(*(features(row) for row in candidates))
    missing = total_features - tested_features
    selected = []
    remaining = set(missing)
    unused = [row for row in candidates if row['N'] not in old_N]
    while remaining:
        # First minimize case count. Then prefer a size well separated from the
        # existing measurements, with deterministic ties.
        anchors = old_N | {row['N'] for row in selected}
        chosen = max((g for g in unused if features(g)&remaining),
                     key=lambda g: (len(features(g)&remaining),
                         min(abs(math.log2(g['N']/n)) for n in anchors), -g['N']))
        selected.append(dict(chosen, reasons=sorted(features(chosen)&remaining)))
        remaining -= features(chosen)
        unused.remove(chosen)
    if HIGH not in old_N and not any(row['N']==HIGH for row in selected):
        selected.append(dict(by_N[HIGH], reasons=[('size_limit', 'inclusive', str(HIGH))]))
    assert len(selected) <= 14, selected
    assert len({g['N'] for g in selected}) == len(selected)
    assert not any(g['N'] in old_N for g in selected)

    same_gate = [SRC/x for x in ['tree_node_real.cpp','tree_node_1D.cpp','fuse_shim.cpp','node_factory.cpp']]
    solution = Path(build['plan']['paths']['build'])/'library/src/solutions.cpp'
    assert solution.is_file()
    evidence = dict(
        method='Static classification from actual generated 64KiB pool and current default planner. Geometry/TPB predictions cross-checked on all 250 existing device runs.',
        scope=SCOPE, primes=PRIMES, N_min=LOW,N_max=HIGH, total_even_smooth_N=sum(counts.values()),
        default_plan_counts=dict(counts), target_TRTRT_N=len(candidates),
        gate_eligible_TRTRT_N=len(candidates),
        gate_eligibility='All modeled direct TRTRT in this scope meet the static gate; not an exhaustive numerical or dispatch test. No workload weights.',
        extended_upper_limit=2*HIGH, extended_TRTRT_N=len(population),
        extended_gate_eligible_TRTRT_N=len(candidates),
        prior_validated_N=len(old_N), prior_validated_combinations=len(validated),
        validation_job='1050906', validation_record=str(VAL), validation_evidence_sha256=sha(VAL),
        library_sha256=arm['library_sha256'], library_build_commit=arm['source_commit'],
        structural_populations={f'{g[0]}/{g[1]}/{g[2]}': count for g,count in
          Counter((x['recursive_first'],x['merge_tr'],x['merge_rt']) for x in candidates).items()},
        recursive_chain_populations={'+'.join(g[0])+f'/outer_RT={int(g[1])}': count for g,count in
          Counter((tuple(x['first_chain']),x['merge_rt']) for x in candidates if x['recursive_first']).items()},
        modeled_feature_count=len(total_features), already_tested_features=len(tested_features),
        missing_features=sorted(missing), selected=selected,
        input_sha256={str(p.relative_to(ROOT)):sha(p) for p in same_gate+[BUILD, VAL, solution, *pool_files]})
    REC.mkdir(parents=True, exist_ok=True)
    dump(REC/'coverage-estimate.json', evidence)
    dump(REC/'selected-cases.json', selected)
    with (REC/'default-trtrt-model.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(candidates[0]), lineterminator='\n')
        writer.writeheader()
        for g in candidates:
            writer.writerow(dict(g,first_chain='+'.join(g['first_chain'])))
    print(json.dumps({k:v for k,v in evidence.items() if k!='input_sha256'},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
