"""Check emitted register assignments against independent LDS ownership maps."""
import argparse
import collections
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import time
import zipfile

RADICES = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 17)
PRECISIONS = {'single': 0, 'double': 1, 'half': 2}
SCHEMES = ('CS_KERNEL_STOCKHAM', 'CS_KERNEL_STOCKHAM_BLOCK_CC',
           'CS_KERNEL_STOCKHAM_BLOCK_RC', 'CS_KERNEL_STOCKHAM_BLOCK_CR')
MARKER = '// register-local Stockham exchange'


def pool_records(evidence):
    ctor = re.compile(r'^kernel = FFTKernel\((true|false), \{([\d,]+)\}, (\d+), (\d+), \{(\d+),(\d+)\}, (true|false), (true|false), (true|false), CS_NONE, 0, 0, \{\}, \{\}\);')
    entry = re.compile(r'^insert_default_entry\(FMKey\((\d+), (\d+), rocfft_precision_(half|single|double), (\w+), (\w+), kernel\.get_kernel_config\(\)\), kernel, .*?, (\d+)\);')
    records = []
    with zipfile.ZipFile(evidence) as archive:
        for name in archive.namelist():
            if not name.startswith('function-pool/'):
                continue
            lines = archive.read(name).decode().splitlines()
            for line, following in zip(lines, lines[1:]):
                c, e = ctor.match(line), entry.match(following)
                if c and e:
                    records.append(dict(N=int(e[1]), N1=int(e[2]), precision=e[3],
                        scheme=e[4], transpose=e[5], lds=int(e[6]),
                        factors=list(map(int, c[2].split(','))), tpt=int(c[5]),
                        tpt1=int(c[6]), wgs=int(c[4]), half=int(c[7] == 'true'),
                        direct=int(c[8] == 'true')))
    return records


def reference(factors, threads, stage):
    """Map all LDS addresses to their producer thread and register."""
    n = math.prod(factors)
    height = math.prod(factors[:stage])
    width, following = factors[stage:stage+2]
    stored = {}
    for butterfly in range(n // width):
        for w in range(width):
            address = (butterfly // height) * width * height + butterfly % height + w * height
            assert address not in stored
            stored[address] = (butterfly % threads, (butterfly // threads) * width + w)
    maps = [dict() for _ in range(threads)]
    for butterfly in range(n // following):
        lane = butterfly % threads
        for w in range(following):
            source_lane, source_register = stored[butterfly + w * (n // following)]
            if source_lane != lane:
                return None
            maps[lane][(butterfly // threads) * following + w] = source_register
    return maps


def run_probe(binary, cases, log):
    inputs = []
    for index, c in enumerate(cases):
        factors, tpt, wgs, precision, half, direct, scheme, guard = c
        inputs.append(f'{index} {scheme} {",".join(map(str, factors))} {tpt} {wgs} '
                      f'{precision} {half} {direct} {guard}\n')
    result = subprocess.run([str(binary)], input=''.join(inputs), text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    if result.stderr:
        log.write(result.stderr)
    # The host HIP loader may print device discovery messages before main.
    stream = io.StringIO(result.stdout)
    output = []
    for index in range(len(cases)):
        while True:
            line = stream.readline()
            assert line, (binary, index, result.stderr)
            header = re.fullmatch(r'(\d+) (\d+)\n', line)
            if header:
                break
            assert index == 0, line
            log.write(line)
        assert int(header[1]) == index
        code = stream.read(int(header[2]))
        assert stream.read(1) == '\n'
        output.append(code)
    assert not stream.read().strip()
    return output


def pass_sections(code):
    starts = list(re.finditer(r'// pass (\d+), width (\d+)\n', code))
    return [code[m.end():starts[i+1].start() if i+1 < len(starts) else len(code)]
            for i, m in enumerate(starts)]


def check_code(case, before, after, map_cache):
    factors, threads, _, _, _, _, _, _ = case
    old_sections, sections = pass_sections(before), pass_sections(after)
    if math.prod(factors) == 1:
        assert before == after
        return 0
    assert len(sections) == len(factors)
    eligible = []
    for stage in range(len(factors)-1):
        key = (factors, threads, stage)
        if key not in map_cache:
            map_cache[key] = reference(factors, threads, stage)
        maps = map_cache[key]
        assert (maps is not None) == (math.prod(factors[:stage]) % threads == 0)
        assert (MARKER in sections[stage]) == (maps is not None)
        if maps is None:
            continue
        eligible.append(stage)
        tail = sections[stage].split(MARKER, 1)[1]
        registers = list(range(math.prod(factors) // threads))
        assignment = re.compile(r'(t|R\[\d+\])\s*=\s*(t|R\[\d+\]);')
        assert not assignment.sub('', tail).strip(), tail
        temporary = None
        for match in assignment.finditer(tail):
            destination, source = match.groups()
            value = temporary if source == 't' else registers[int(source[2:-1])]
            if destination == 't':
                temporary = value
            else:
                registers[int(destination[2:-1])] = value
        expected = dict(enumerate(registers))
        assert all(mapping == expected for mapping in maps), (case, stage)
        consumer_prefix = sections[stage+1].split('FwdRad', 1)[0]
        assert 'lds_complex[' not in consumer_prefix
        assert 'lds_real[' not in consumer_prefix
        assert '__syncthreads' not in consumer_prefix

    if not eligible:
        assert before == after, case
    else:
        # Every unaffected pass keeps its old generated code byte for byte.
        for stage in range(len(factors)):
            if stage not in eligible and stage-1 not in eligible:
                assert old_sections[stage] == sections[stage], (case, stage)
        # The final pass retains butterfly and large-twiddle/cache operations.
        old_tail = old_sections[-1][old_sections[-1].index('FwdRad'):]
        new_tail = sections[-1][sections[-1].index('FwdRad'):]
        assert old_tail == new_tail, case
    return len(eligible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    exp = root / 'experiments/EXP-132'
    out = exp / 'records/implementation-20261102'
    build = exp / 'artifacts/build/host-generator'
    records = pool_records(root / 'experiments/EXP-131/records/prime-products-next-20261102/research-evidence.zip')
    cases = set()
    for r in records:
        if r['N1']:
            product, split = 1, 0
            while product < r['N']:
                product *= r['factors'][split]
                split += 1
            for factors, tpt in [(r['factors'][:split], r['tpt']),
                                 (r['factors'][split:], r['tpt1'])]:
                cases.add((tuple(factors), tpt, r['wgs'], PRECISIONS[r['precision']],
                           r['half'], r['direct'], SCHEMES[0], 1))
        elif r['scheme'] in SCHEMES:
            cases.add((tuple(r['factors']), r['tpt'], r['wgs'], PRECISIONS[r['precision']],
                       r['half'], r['direct'], r['scheme'], 0))
    pool_cases = len(cases)
    # Extra configurations test generated code outside the current function pool.
    def enumerate_factors(factors, length):
        if len(factors) >= 2:
            for threads in range(1, min(length, 16)+1):
                cases.add((tuple(factors), threads, threads, 1,
                           len(factors) % 2, 0, SCHEMES[0], 0))
        for radix in RADICES:
            if length * radix <= 64:
                enumerate_factors(factors + [radix], length * radix)
    enumerate_factors([], 1)
    # Test the same eligible shapes in full/half, all precisions and all tilings.
    for factors, threads in [((10,5,3),5), ((17,3,8),17), ((3,)*5,27),
                             ((8,8,4,4),64), ((13,2,2,4,2,2,2),208)]:
        for precision, half, scheme, guard in itertools.product(range(3), range(2), SCHEMES, range(2)):
            cases.add((factors, threads, threads, precision, half, 0, scheme, guard))
    cases = sorted(cases)
    map_cache = {}
    counters = collections.Counter()
    failures = []
    start = time.monotonic()
    smoke = [((10,5,3),5,5,1,0,0,SCHEMES[0],0),
             ((3,)*5,27,27,1,1,0,SCHEMES[2],0)]
    with (out/'probe-smoke.log').open('w') as log:
        old = run_probe(build/'probe-before', smoke, log)
        new = run_probe(build/'probe-after', smoke, log)
        for case, before, after in zip(smoke, old, new):
            check_code(case, before, after, map_cache)
    with (out/'generator-case-checks.csv').open('w', newline='') as f, \
         (out/'probe-runtime.log').open('w') as log, \
         zipfile.ZipFile(exp/'artifacts/build/generated-device-functions.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        writer = csv.writer(f)
        writer.writerow(['factors','TPT','WGS','precision','half_LDS','direct','scheme','write_guard',
                         'eligible_boundaries','before_sha256','after_sha256','status'])
        for offset in range(0, len(cases), 64):
            batch = cases[offset:offset+64]
            old = run_probe(build/'probe-before', batch, log)
            new = run_probe(build/'probe-after', batch, log)
            for local_index, (case, before, after) in enumerate(zip(batch, old, new)):
                try:
                    count = check_code(case, before, after, map_cache)
                    status = 'PASS'
                except Exception as error:
                    count, status = 0, 'FAIL'
                    failures.append(dict(case=case, phase='emitted-code equivalence',
                                         error=repr(error), exit_code=1))
                counters['configurations'] += 1
                counters['hit_configurations'] += bool(count)
                counters['boundaries'] += count
                writer.writerow([','.join(map(str,case[0])), *case[1:], count,
                                 hashlib.sha256(before.encode()).hexdigest(),
                                 hashlib.sha256(after.encode()).hexdigest(), status])
                archive.writestr(f'{offset+local_index:05d}.cpp', after)
    # Partial-pass CC uses an independently scaled LDS mapping. For M>=2,
    # thread zero's last input comes from source butterfly j*M*H*G >= L/r,
    # beyond any butterfly produced by thread zero. No whole exchange is local.
    partial_witnesses = 0
    for factors, threads, stage in map_cache:
        n = math.prod(factors)
        r, s = factors[stage:stage+2]
        h, g = math.prod(factors[:stage]), math.prod(factors[stage+2:])
        for m in RADICES:
            source_butterfly = (s-1)*m*h*g
            source_address = (source_butterfly // (m*h)) * (r*m*h) + source_butterfly % (m*h)
            assert source_address == (s-1) * (n // s) * m
            assert source_butterfly >= n // r
            partial_witnesses += 1
    summary = dict(complete=not failures, pool_records=len(records), pool_probe_cases=pool_cases,
                   **counters, distinct_reference_boundaries=len(map_cache),
                   smoke_cases=len(smoke), failures=failures,
                   partial_pass_CC_cross_thread_witnesses=partial_witnesses,
                   actual_emitted_assignments_match_all_thread_LDS_reference=not failures,
                   eligible_producer_store_and_consumer_load_eliminated=not failures,
                   unaffected_functions_and_final_computation_unchanged=not failures,
                   elapsed_seconds=time.monotonic()-start, gpu_execution=False)
    (out/'generator-validation.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
