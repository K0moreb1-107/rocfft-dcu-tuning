"""Static exploration of the retained EXP131 source, pool and measured matrix."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import zipfile
from pathlib import Path

PRIMES = (2, 3, 5, 7, 11, 13, 17)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def factor(n):
    powers = {}
    for p in PRIMES:
        count = 0
        while n % p == 0:
            n //= p
            count += 1
        powers[str(p)] = count
    assert n == 1
    return powers


def ownership(kernel):
    n, factors, tpt, tpb = (kernel[k] for k in ('N', 'factors', 'tpt', 'tpb'))
    assert math.prod(factors) == n and kernel['wgs'] == tpt*tpb
    cumulative, boundaries = 1, []
    for stage, (width, following) in enumerate(zip(factors, factors[1:])):
        stored = {}
        for butterfly in range(n//width):
            lane, height = butterfly % tpt, butterfly//tpt
            for w in range(width):
                index = (butterfly//cumulative)*width*cumulative + butterfly % cumulative + w*cumulative
                assert index not in stored
                stored[index] = (lane, height*width+w)
        assert len(stored) == n
        consumed, same, cross_linear, cross_interleaved = 0, 0, 0, 0
        register_maps = [dict() for _ in range(tpt)]
        for butterfly in range(n//following):
            lane, height = butterfly % tpt, butterfly//tpt
            for w in range(following):
                source_lane, source_register = stored[butterfly+w*n//following]
                consumed += 1
                if source_lane == lane:
                    same += 1
                register_maps[lane][height*following+w] = (source_lane, source_register)
                for slot in range(tpb):
                    cross_linear += (source_lane+slot*tpt)//64 != (lane+slot*tpt)//64
                    cross_interleaved += (source_lane*tpb+slot)//64 != (lane*tpb+slot)//64
        assert consumed == n
        local = same == n
        patterns = {tuple(sorted((dest, src_reg) for dest, (src_lane, src_reg) in mapping.items()))
                    for mapping in register_maps}
        item = dict(after_pass=stage, width=width, next_width=following,
                    register_local=local, same_thread_fraction=same/n,
                    cross_wave_linear_fraction=cross_linear/(n*tpb),
                    cross_wave_interleaved_fraction=cross_interleaved/(n*tpb))
        if local:
            item.update(uniform_permutation=len(patterns) == 1,
                        distinct_permutations=len(patterns),
                        example_destination_to_source={str(k):v[1] for k,v in register_maps[0].items()})
        boundaries.append(item)
        cumulative *= width
    return boundaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.evidence) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        for name, record in manifest.items():
            data = archive.read(name)
            assert len(data) == record['size'] and hashlib.sha256(data).hexdigest() == record['sha256']
        factory = archive.read('current-source/library/src/node_factory.cpp').decode()
        clean = re.sub(r'/\*.*?\*/|//[^\n]*', '', factory, flags=re.S)
        block = clean.split('NodeFactory::Map1DLength const NodeFactory::map1DLengthDouble = {', 1)[1].split('\n};', 1)[0]
        pairs = [(int(n), int(c)) for n,c in re.findall(r'\{(\d+),\s*(\d+)\}', block)]
        length_map = dict(pairs)
        assert len(length_map) == len(pairs) and length_map[65536] == 256
        records = []
        constructor = re.compile(r'^kernel = FFTKernel\((true|false), \{([\d,]+)\}, (\d+), (\d+), \{(\d+),(\d+)\}, (true|false), (true|false), (true|false), CS_NONE, 0, 0, \{\}, \{\}\);')
        entry = re.compile(r'^insert_default_entry\(FMKey\((\d+), 0, rocfft_precision_double, (CS_KERNEL_STOCKHAM(?:_BLOCK_[A-Z]+)?), (\w+), kernel\.get_kernel_config\(\)\), kernel, .*?, (\d+)\);')
        for name in archive.namelist():
            if not name.startswith('function-pool/'):
                continue
            lines = archive.read(name).decode().splitlines()
            for i, line in enumerate(lines[:-1]):
                m, k = constructor.match(line), entry.match(lines[i+1])
                if m and k:
                    records.append(dict(N=int(k[1]), scheme=k[2], transpose=k[3], lds_key=int(k[4]),
                        three_step=m[1] == 'true', factors=list(map(int, m[2].split(','))),
                        tpb=int(m[3]), wgs=int(m[4]), tpt=int(m[5]), half_lds=m[7] == 'true',
                        direct=m[8] == 'true', source=name, line=i+1))
        diagnostic = json.loads(archive.read('experiments/EXP-131/runs/EXP-131-z2z-speedup-diagnose-20261101/z2z-reason/diagnostic-summary.json'))
    pool = [r for r in records if r['lds_key'] == 65536]
    cc = {r['N']:r for r in pool if r['scheme'] == 'CS_KERNEL_STOCKHAM_BLOCK_CC'}
    rc = {r['N']:r for r in pool if r['scheme'] == 'CS_KERNEL_STOCKHAM_BLOCK_RC' and r['transpose'] == 'TILE_ALIGNED'}

    def choices(n, real=False):
        output = []
        for c,k in cc.items():
            q = n//c
            if n % c or q not in rc:
                continue
            col_bytes = c*k['tpb']*16//(2 if k['half_lds'] else 1)
            row_bytes = q*rc[q]['tpb']*16
            if max(col_bytes, row_bytes) > 65536:
                continue
            if real and (not k['direct'] or q < k['tpb'] or k['tpb'] < (2 if k['half_lds'] else 1)):
                continue
            output.append(dict(C=c, Q=q, column_data_bytes=col_bytes, row_data_bytes=row_bytes,
                               row_aligned=c % rc[q]['tpb'] == 0))
        return output

    measured = json.loads(args.matrix.read_text())
    assert measured['job_id'] == '1012931' and len(measured['rows']) == 582
    sizes = sorted({r['N'] for r in measured['rows']})
    assert len(sizes) == 194 and all(n % 2 == 0 for n in sizes)
    rows = [dict(N=n, prime_powers=factor(n),
                 complex=dict(current_C=length_map.get(n), choices=choices(n)),
                 real=dict(internal_N=n//2, current_C=length_map.get(n//2), choices=choices(n//2, True)))
            for n in sizes]
    assert all(r['real']['choices'] and r['real']['current_C'] for r in rows)
    missing = [r['N'] for r in rows if not r['complex']['choices']]
    assert len(missing) == 119
    role_candidates = {}
    for n in missing:
        for role, existing, absent in [('RC', cc, rc), ('CC', rc, cc)]:
            for other in existing:
                size = n//other
                if n % other or size in absent or not 17 <= size <= 4096:
                    continue
                item = role_candidates.setdefault((role,size), dict(role=role, length=size, sizes=[]))
                item['sizes'].append(n)
    ranked = sorted(role_candidates.values(), key=lambda r:(-len(r['sizes']), r['length'], r['role']))
    for item in ranked:
        item['coverage_count'] = len(item['sizes'])
    real_rows = sorted({r['real']['internal_N']//r['real']['current_C'] for r in rows})
    doubled_rows = sorted({2*q for q in real_rows if 2*q not in rc})
    doubled_candidates = [r for r in ranked if r['role'] == 'RC' and r['length'] in doubled_rows]
    covered = set().union(*(set(r['sizes']) for r in doubled_candidates))
    assert covered == set(missing) and len(doubled_rows) == 13
    first_three = set().union(*(set(r['sizes']) for r in doubled_candidates if r['length'] in [2048,1250,2662]))
    assert len(first_three) == 56
    universe = []

    def recurse(i, value):
        if i == len(PRIMES):
            if value >= 65536:
                universe.append(value)
            return
        while value <= 2**24:
            recurse(i+1, value)
            value *= PRIMES[i]

    recurse(0, 1)
    universe.sort()
    assert len(universe) == len(set(universe)) == 13582
    with (args.out/'smooth-size-coverage.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        columns = ['N', 'odd', *['e'+str(p) for p in PRIMES], 'registered_C', 'existing_pair_count']
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for n in universe:
            writer.writerow(dict(N=n, odd=int(n % 2 != 0),
                **{'e'+p:e for p,e in factor(n).items()},
                registered_C=length_map.get(n, ''), existing_pair_count=len(choices(n))))
    exchanges = []
    for k in pool:
        if k['scheme'] == 'CS_KERNEL_STOCKHAM_BLOCK_RC' and k['transpose'] != 'TILE_ALIGNED':
            continue
        if k['scheme'] not in ['CS_KERNEL_STOCKHAM', 'CS_KERNEL_STOCKHAM_BLOCK_CC', 'CS_KERNEL_STOCKHAM_BLOCK_RC']:
            continue
        if k['N'] > 4096:
            continue
        exchanges.append(dict(kernel=k, boundaries=ownership(k)))
    # Independently verify the two square register-transpose examples.
    for n,tpt,radix,scheme in [(243,27,3,'CS_KERNEL_STOCKHAM_BLOCK_RC'), (1024,64,4,'CS_KERNEL_STOCKHAM_BLOCK_CC')]:
        e = next(r for r in exchanges if r['kernel']['N'] == n and r['kernel']['scheme'] == scheme)
        last = e['boundaries'][-1]
        assert last['register_local'] and last['uniform_permutation']
        expected = {str(h*radix+w):w*radix+h for h in range(radix) for w in range(radix)}
        assert last['example_destination_to_source'] == expected
        assert e['kernel']['tpt'] == tpt
    assert diagnostic['complete'] and not diagnostic['failures'] and len(diagnostic['cases']) == 8
    checked = 0
    diagnostic_rows = []
    for case in diagnostic['cases']:
        item = dict(N=case['N'], versions={})
        for arm, arm_data in case['arms'].items():
            for field in ['metadata_numerical', 'profile_numerical']:
                check = arm_data[field]['check']
                assert check['check'] == 'PASS' and all(0 <= float(check[k]) < 1e-9 for k in ['err_a','err_b'])
                checked += 1
            item['versions'][arm] = dict(schemes=arm_data['plan_schemes'], kernels=arm_data['kernel_names'],
                per_kernel_us=[r['stats_us']['median'] for r in arm_data['kernels']],
                instrumented_kernel_sum_median_us=arm_data['window_kernel_sum_us']['median'])
        diagnostic_rows.append(item)
    facts = dict(complete=True, mode='CPU static exploration; no new GPU tasks or production edits',
        source_commit='9521bf68cd83134abbeb2d250ff5e3f486ed784d',
        evidence_sha256=hashlib.sha256(args.evidence.read_bytes()).hexdigest(),
        pool_CC_count=len(cc), pool_RC_count=len(rc),
        matrix=dict(N=194, cases=582, all_even=True, all_17_smooth=True,
                    real_multiple_pairs=sum(len(r['real']['choices']) > 1 for r in rows),
                    complex_multiple_pairs=sum(len(r['complex']['choices']) > 1 for r in rows),
                    complex_without_existing_pair=len(missing),
                    unmapped_with_existing_pair=sum(r['complex']['current_C'] is None and bool(r['complex']['choices']) for r in rows)),
        universe=dict(lower=65536, upper=2**24, sizes=len(universe),
                      odd=sum(n % 2 != 0 for n in universe),
                      with_registered_CC=sum(n in length_map for n in universe)),
        register_local_small_kernels=sum(r['kernel']['scheme'] == 'CS_KERNEL_STOCKHAM' and any(b['register_local'] for b in r['boundaries']) for r in exchanges),
        uniform_local_small_kernels=sum(r['kernel']['scheme'] == 'CS_KERNEL_STOCKHAM' and any(b['register_local'] and b['uniform_permutation'] for b in r['boundaries']) for r in exchanges),
        doubled_row_family=dict(new_rows=doubled_rows, missing_complex_sizes_covered=len(covered),
                                first_three_rows=[2048,1250,2662], first_three_coverage=len(first_three)),
        previous_diagnostic=dict(job='1013296', complete=True, numerical_checks=checked))
    assert facts['matrix']['real_multiple_pairs'] == 66 and facts['matrix']['complex_multiple_pairs'] == 29
    write(args.out/'facts.json', facts)
    write(args.out/'existing-pairs.json', rows)
    write(args.out/'new-role-coverage.json', ranked)
    write(args.out/'doubled-row-family.json', dict(real_rows=real_rows, new_RC_rows=doubled_rows,
        note='Algebraic candidate coverage; each new role requires code generation, resource checks and paired performance measurement.',
        candidates=doubled_candidates, first_three_coverage=sorted(first_three)))
    write(args.out/'ownership.json', exchanges)
    write(args.out/'diagnostic-1013296-compact.json', diagnostic_rows)
    print(json.dumps(facts))


if __name__ == '__main__':
    main()
