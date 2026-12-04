"""Order EXP139 screening by the default function pool and known call signatures."""

from collections import defaultdict, deque
import json
from math import isqrt
from pathlib import Path
import re


ROOT = Path('/public/home/zhangkewei/zr')
EXP139 = ROOT / 'experiments/EXP-139'
EXP137 = ROOT / 'experiments/EXP-137'
BUILD = EXP139 / 'runs/EXP-139-cc-precision-build-20261119/build-provenance.json'
SRC = ROOT / 'rocm-libraries-rocm-7.2.2/projects/rocfft/library/src/node_factory.cpp'
AUDIT = EXP137 / 'artifacts/preflight/sbrr-inline-20261117/other-device-calls/previous-trtrt.json'
FORMS = ('z2z_1d', 'd2z_1d', 'z2d_1d')
GOAL = 300
MINIMUM, MAXIMUM = 2**16, 2**24
PILOT = [dict(N=n, func='z2z_1d') for n in (1193859, 70875, 556325, 2958032, 15187500, 12441600)]
PILOT += [dict(N=n, func=f) for n in (2387718, 5916064) for f in FORMS[1:]]
SEEDS = (287980, 371280, 490875, 556325, 1003833, 1193859, 1529437, 1859375,
         2314125, 2958032, 3882417, 4571504, 5834430, 7683200, 9219840, 15187500,
         2387718, 5916064)


def read(path):
    return json.loads(path.read_bytes())


def stockham_entries(build):
    directory = Path(build['plan']['paths']['build']) / 'library/src/device'
    if not directory.resolve().is_relative_to(EXP139):
        raise ValueError(f'Unexpected function pool: {directory}')
    pattern = re.compile(
        r'kernel = FFTKernel\((?:true|false), \{([0-9,]+)\}, (\d+), (\d+), \{(\d+),\d+\}[^\n]*\n'
        r'\s*insert_default_entry\(FMKey\((\d+), 0, rocfft_precision_double, '
        r'CS_KERNEL_STOCKHAM, [^\n]+, 65536\);')
    entries = {}
    for path in sorted(directory.glob('function_pool_init_*.cpp')):
        for factors, tpb, wgs, tpt, length in pattern.findall(path.read_text()):
            n = int(length)
            if n in entries:
                raise ValueError(f'Duplicate default SBRR length: {n}')
            entries[n] = (factors.replace(',', '_'), int(tpb), int(wgs), int(tpt))
    if len(entries) != 455:
        raise ValueError('EXP139 function pool differs from the estimate')
    return entries


def historical_signatures(entries):
    target = re.compile(r'_((?:fwd|back))_len_(\d+)_factors_([0-9_]+)_wgs_(\d+)_tpt_(\d+)'
                        r'_halfLds_dim_1_dp_(ip|op)_')
    signatures = set()
    for obj in read(AUDIT)['objects']:
        if not any('_SBRR_device' in call['callee'] for call in obj['linked_calls']):
            continue
        direction, length, factors, wgs, tpt, placement = target.search(obj['name']).groups()
        n = int(length)
        if (factors, int(wgs), int(tpt)) != tuple(v for i, v in enumerate(entries[n]) if i != 1):
            raise ValueError(f'EXP139 tuning differs for {obj["name"]}')
        signatures.add((direction, n, placement))
    return signatures


def smooth_lengths():
    primes = (2, 3, 5, 7, 11, 13, 17)

    def generate(n, index):
        if index == len(primes):
            if n >= MINIMUM:
                yield n
            return
        while n <= MAXIMUM:
            yield from generate(n, index + 1)
            n *= primes[index]

    return sorted(generate(1, 0))


def ordered_parents(build):
    entries = stockham_entries(build)
    signatures = historical_signatures(entries)
    source = re.sub(r'/\*.*?\*/|//[^\n]*', '', SRC.read_text(), flags=re.S)

    def length_map(name):
        block = re.search(r'NodeFactory::' + name + r'\s*=\s*\{(.*?)\n\};', source, re.S)[1]
        return {int(a): int(b) for a, b in re.findall(r'\{\s*(\d+)\s*,\s*(\d+)\s*\}', block)}

    cc, explicit = length_map('map1DLengthDouble'), length_map('map1DLengthTRTRT')
    entries_desc = sorted(entries, reverse=True)
    preferred = defaultdict(dict)
    fallback = []
    smooth = smooth_lengths()
    for n in smooth:
        if n in cc or n in entries:
            continue
        # The planner prefers the near-square pair and puts factor1 first.
        if n in explicit:
            left = explicit[n]
        elif n.bit_count() == 1:
            left = 2 ** ((n.bit_length() - 1) // 2)
        else:
            root = isqrt(n)
            i = next(i for i, length in enumerate(entries_desc) if length <= root)
            if i and entries_desc[i] ** 2 < n:
                i -= 1
            left = next((p for p in entries_desc[i:] if n % p == 0 and n // p in entries), 0)
        right = n // left if left and n % left == 0 else 0
        if left not in entries or right not in entries or max(entries[left][1], entries[right][1]) >= 4:
            continue
        for f, direction, scale in zip(FORMS, ('fwd', 'fwd', 'back'), (1, 2, 2)):
            parent = scale * n
            if parent > MAXIMUM:
                continue
            matches = [leaf for leaf, place in ((left, 'ip'), (right, 'op'))
                       if (direction, leaf, place) in signatures]
            if matches:
                preferred[parent][f] = min(matches)

    groups = defaultdict(deque)
    for n, forms in sorted(preferred.items()):
        family = 'both' if 'z2z_1d' in forms and len(forms) > 1 else ('complex' if 'z2z_1d' in forms else 'real')
        if n not in SEEDS:
            groups[(family, min(forms.values()), n.bit_length() - 1)].append(n)
    queue = [n for n in SEEDS if n in preferred]
    while groups:
        for key in sorted(groups):
            queue.append(groups[key].popleft())
            if not groups[key]:
                del groups[key]
    fallback = sorted((set(smooth) | set(entries) | {2*n for n in entries}) - set(queue))
    if len(queue) != len(preferred):
        raise ValueError('Missing preferred parent sizes')
    return dict(goal=GOAL, source_commit=build['arm']['source_commit'], pilot=PILOT,
                preferred=[dict(N=n, priority=list(preferred[n])) for n in queue], fallback=fallback)


if __name__ == '__main__':
    print(json.dumps(ordered_parents(read(BUILD)), indent=2))
