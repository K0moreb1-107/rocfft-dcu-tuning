"""Prove and enumerate general thread-local Stockham register permutations."""
import argparse
import collections
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path

RADICES = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 17)
SCHEMES = ('CS_KERNEL_STOCKHAM', 'CS_KERNEL_STOCKHAM_BLOCK_CC',
           'CS_KERNEL_STOCKHAM_BLOCK_RC', 'CS_KERNEL_STOCKHAM_BLOCK_CR')


def reference(factors, threads, stage):
    """Enumerate the current store/load equations independently of the shortcut."""
    n, height = math.prod(factors), math.prod(factors[:stage])
    width, next_width = factors[stage:stage+2]
    stored = {}
    for b in range(n//width):
        for w in range(width):
            address = (b//height)*width*height + b % height + w*height
            assert address not in stored
            stored[address] = (b % threads, (b//threads)*width+w)
    assert len(stored) == n
    maps = [dict() for _ in range(threads)]
    for b in range(n//next_width):
        lane = b % threads
        for w in range(next_width):
            source_lane, source_register = stored[b+w*n//next_width]
            if source_lane != lane:
                return None
            maps[lane][(b//threads)*next_width+w] = source_register
    return maps


def permutation(factors, threads, stage):
    height = math.prod(factors[:stage])
    if height % threads:
        return None
    width, following = factors[stage:stage+2]
    tail, k = math.prod(factors[stage+2:]), height//threads
    count = math.prod(factors)//threads
    result = []
    for h in range(count//following):
        quotient, remainder = divmod(h, k)
        for w in range(following):
            result.append(width*(k*(quotient//width+w*tail)+remainder)+quotient % width)
    assert sorted(result) == list(range(count))
    return result


def moves(perm):
    """Produce constant-register assignments using one reusable temporary."""
    output, visited = [], set()
    for start in range(len(perm)):
        if start in visited or perm[start] == start:
            continue
        output.append(('save', start))
        current = start
        while perm[current] != start:
            visited.add(current)
            output.append(('copy', current, perm[current]))
            current = perm[current]
        visited.add(current)
        output.append(('restore', current))
    return output


def validate(factors, threads, stage):
    actual = reference(factors, threads, stage)
    perm = permutation(factors, threads, stage)
    assert (actual is None) == (perm is None), (factors, threads, stage)
    if perm is None:
        return
    expected = dict(enumerate(perm))
    assert all(mapping == expected for mapping in actual)
    registers = list(range(len(perm)))
    for op in moves(perm):
        if op[0] == 'save':
            temporary = registers[op[1]]
        elif op[0] == 'copy':
            registers[op[1]] = registers[op[2]]
        else:
            registers[op[1]] = temporary
    assert registers == perm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.evidence) as archive:
        records = []
        ctor = re.compile(r'^kernel = FFTKernel\((true|false), \{([\d,]+)\}, (\d+), (\d+), \{(\d+),(\d+)\}, (true|false), (true|false), (true|false), CS_NONE, 0, 0, \{\}, \{\}\);')
        entry = re.compile(r'^insert_default_entry\(FMKey\((\d+), (\d+), rocfft_precision_(half|single|double), (\w+), (\w+), kernel\.get_kernel_config\(\)\), kernel, .*?, (\d+)\);')
        for name in archive.namelist():
            if not name.startswith('function-pool/'):
                continue
            lines = archive.read(name).decode().splitlines()
            for i, line in enumerate(lines[:-1]):
                m, e = ctor.match(line), entry.match(lines[i+1])
                if m and e:
                    records.append(dict(N=int(e[1]), N1=int(e[2]), precision=e[3], scheme=e[4],
                        transpose=e[5], lds_key=int(e[6]), factors=list(map(int,m[2].split(','))),
                        tpb=int(m[3]), wgs=int(m[4]), tpt=int(m[5]), tpt1=int(m[6]),
                        half_lds=m[7] == 'true', file=name, line=i+1))
    tested, hits = set(), []
    summary, two_dim = {}, {}

    def check(factors, threads):
        eligible = []
        for stage in range(len(factors)-1):
            key = (tuple(factors), threads, stage)
            if key not in tested:
                validate(factors, threads, stage)
                tested.add(key)
            p = permutation(factors, threads, stage)
            if p is not None:
                eligible.append(dict(stage=stage, prefix=math.prod(factors[:stage]),
                    width=factors[stage], next_width=factors[stage+1], permutation=p,
                    register_moves=moves(p)))
        return eligible

    for record in records:
        factors = record['factors']
        if record['N1']:
            product, split = 1, 0
            while product < record['N']:
                product *= factors[split]
                split += 1
            assert product == record['N'] and math.prod(factors[split:]) == record['N1']
            axis_hits = [check(factors[:split],record['tpt']), check(factors[split:],record['tpt1'])]
            group = two_dim.setdefault(record['precision']+'|'+str(record['lds_key']),
                                        dict(configs=0, hit_configs=0, axes=0, boundaries=0))
            group['configs'] += 1
            if any(axis_hits):
                group['hit_configs'] += 1
                group['axes'] += sum(bool(axis) for axis in axis_hits)
                group['boundaries'] += sum(map(len, axis_hits))
            continue
        assert math.prod(factors) == record['N']
        eligible = check(factors, record['tpt'])
        if record['scheme'] not in SCHEMES or record['transpose'] not in ('NONE','TILE_ALIGNED'):
            continue
        key = record['precision']+'|'+str(record['lds_key'])+'|'+record['scheme']
        group = summary.setdefault(key, dict(configs=0, hit_configs=0, boundaries=0))
        group['configs'] += 1
        if eligible:
            group['hit_configs'] += 1
            group['boundaries'] += len(eligible)
            hits.append(dict(**record, exchanges=eligible))

    # Enumerate all ordered native-radix products <=128, including TPT values
    # that do not divide the length and thus involve extra/idle thread work.
    exhaustive_configs = 0

    def enumerate_products(factors, n):
        nonlocal exhaustive_configs
        if len(factors) >= 2:
            for threads in range(1, min(n,32)+1):
                check(factors, threads)
                exhaustive_configs += 1
        for radix in RADICES:
            if n*radix <= 128:
                enumerate_products(factors+[radix], n*radix)

    enumerate_products([], 1)
    dp = [r for r in hits if r['precision'] == 'double' and r['lds_key'] == 65536]
    assert len(dp) == 67 and sum(len(r['exchanges']) for r in dp) == 75
    for r in dp:
        # For a fixed configuration, eligible boundaries form a suffix.
        indices = [e['stage'] for e in r['exchanges']]
        assert indices == list(range(indices[0], len(r['factors'])-1))
    selected = [r for r in dp if r['N'] in (243,1024,150,408,510,1664)]
    result = dict(complete=True, production_changes=False, new_GPU_tasks=False,
        criterion='prefix_product_before_current_stage % threads_per_transform == 0',
        applicable_index_map='StockhamKernel ordinary stage store/load equations, native radix widths >=2',
        all_pool_records=len(records), tested_distinct_boundaries=len(tested),
        exhaustive_product_limit=128, exhaustive_tpt_limit=32, exhaustive_configurations=exhaustive_configs,
        all_reference_maps_and_inplace_cycles_pass=True, summary=summary,
        two_dimensional_internal_axis_summary=two_dim,
        DP_64KiB=dict(configs=67, boundaries=75,
            full_LDS_configs=sum(not r['half_lds'] for r in dp),
            half_LDS_configs=sum(r['half_lds'] for r in dp),
            full_LDS_boundaries=sum(len(r['exchanges']) for r in dp if not r['half_lds']),
            half_LDS_boundaries=sum(len(r['exchanges']) for r in dp if r['half_lds']),
            existing_specialized_configs=1, existing_specialized_boundaries=1,
            newly_covered_configs=66, newly_covered_boundaries=74),
        evidence_sha256=hashlib.sha256(a.evidence.read_bytes()).hexdigest())
    for name,value in [('coverage.json',result),('eligible-configurations.json',hits),('examples.json',selected)]:
        (a.out/name).write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
