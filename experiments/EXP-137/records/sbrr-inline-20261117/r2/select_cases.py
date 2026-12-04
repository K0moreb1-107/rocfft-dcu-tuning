"""Choose an EXP137 z2z matrix by default planner geometry, before timing."""
import json
import math
import re
from pathlib import Path

ROOT = Path('/public/home/zhangkewei/zr')
EXP = ROOT / 'experiments/EXP-137'
RECORD = EXP / 'runs/EXP-137-pow2-cc-fallback-build-20261114/build-provenance.json'
SRC = ROOT / 'rocm-libraries-rocm-7.2.2/projects/rocfft/library/src/node_factory.cpp'


def partition_plan():
    build = json.loads(RECORD.read_bytes())
    assert build['arm']['source_commit'] == 'd6561377da1943dc63111ed025a7151d47b025d1'
    pool_dir = Path(build['plan']['paths']['build']) / 'library/src/device'
    assert pool_dir.resolve().is_relative_to(EXP)
    pool = {}
    for path in sorted(pool_dir.glob('function_pool_init_*.cpp')):
        assert path.resolve().is_relative_to(EXP)
        pair = re.compile(
            r'kernel = FFTKernel\((?:true|false), \{([0-9,]+)\}, (\d+), (\d+), \{(\d+),\d+\}[^\n]*\n'
            r'\s*insert_default_entry\(FMKey\((\d+), 0, rocfft_precision_double, '
            r'CS_KERNEL_STOCKHAM, [^\n]+, 65536\);')
        for factors, tpb, wgs, tpt, length in pair.findall(path.read_text()):
            n = int(length)
            assert n not in pool
            factors = list(map(int, factors.split(',')))
            pool[n] = dict(n=n, factors=factors, tpb=int(tpb), wgs=int(wgs), tpt=int(tpt),
                           registers=max(math.ceil(n / (f * int(tpt))) * f for f in factors))
    assert len(pool) > 400

    text = re.sub(r'/\*.*?\*/|//[^\n]*', '', SRC.read_text(), flags=re.S)

    def read_map(name):
        block = re.search(r'NodeFactory::' + name + r'\s*=\s*\{(.*?)\n\};', text, re.S)
        assert block, name
        return {int(n): int(f) for n, f in re.findall(r'\{\s*(\d+)\s*,\s*(\d+)\s*\}', block[1])}

    cc, trtrt = read_map('map1DLengthDouble'), read_map('map1DLengthTRTRT')
    lengths = sorted(pool, reverse=True)
    primes = [2, 3, 5, 7, 11, 13, 17]

    def smooth(value, i):
        if i == len(primes):
            if value >= 65536:
                yield value
            return
        while value <= 2**24:
            yield from smooth(value, i + 1)
            value *= primes[i]

    def first_leaf(n):
        if n in trtrt:
            return trtrt[n]
        if n.bit_count() == 1:
            return 2 ** ((n.bit_length() - 1) // 2)
        root = math.sqrt(n)
        i = next(i for i, length in enumerate(lengths) if length <= root)
        if i and lengths[i] < root:
            i -= 1
        return next((p for p in lengths[i:] if n % p == 0 and n // p in pool), 0)

    candidates = []
    for n in sorted(smooth(1, 0)):
        if n in cc or n in pool:
            continue
        a = first_leaf(n)
        b = n // a if a and n % a == 0 else 0
        if a in pool and b in pool and max(pool[a]['tpb'], pool[b]['tpb']) < 4:
            candidates.append(dict(N=n, a=pool[a], b=pool[b]))
    return build, pool, candidates


def select(candidates):
    # At most six per octave. Favor both high register counts and smaller controls.
    # A length with matched tuning is only a prediction until the actual plan is inspected.
    selected = []
    all_leaves = set()
    for power in range(16, 24):
        group = [c for c in candidates if min(c['N'].bit_length() - 1, 23) == power]
        if not group:
            continue
        for index, position in enumerate((.12, .50, .88)):
            focus = power + position
            ordered = sorted(group, key=lambda c: abs(math.log2(c['N']) - focus))
            band = ordered[:max(10, len(ordered)//7)]
            for direction, label in [(-1, 'low-register control'), (1, 'high-register candidate')]:
                pool = [c for c in band if c not in selected]
                if not pool:
                    break
                chosen = max(pool, key=lambda c: (
                    direction * max(c['a']['registers'], c['b']['registers']),
                    len({c['a']['n'], c['b']['n']} - all_leaves),
                    -abs(math.log2(c['N']) - focus)))
                chosen['selection'] = f'{label}, octave {power}, position {index + 1}'
                selected.append(chosen)
                all_leaves.update((chosen['a']['n'], chosen['b']['n']))
    return sorted(selected, key=lambda c: c['N'])


if __name__ == '__main__':
    _build, kernel_pool, candidates = partition_plan()
    selected = select(candidates)
    print(json.dumps(dict(pool=len(kernel_pool), predicted_cases=len(candidates),
                          selected=selected), indent=2))
