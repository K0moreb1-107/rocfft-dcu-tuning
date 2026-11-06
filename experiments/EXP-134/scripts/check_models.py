"""EXP134: CPU proofs by enumeration; not a substitute for GPU validation."""
import cmath
import csv
import json
import math
import sys
from pathlib import Path


def check(matrix):
    rows = list(csv.DictReader(Path(matrix).open(encoding="utf-8-sig", newline="")))
    tiles = ios = phases = 0
    max_error = 0.0
    for row in rows:
        l, r, n = (int(row[k]) for k in ('L', 'R', 'N'))
        assert n == 2 * l * r
        for inverse in (False, True):
            width, height = (l, r // 2 + 1) if inverse else (l // 2 + 1, r)
            for bx in {0, (width - 1) // 32}:
                for by in {0, (height - 1) // 32}:
                    written = {}
                    consumed = set()
                    for ty in range(8):
                        for tx in range(32):
                            for i in range(4):
                                x, y = bx * 32 + tx, by * 32 + ty + 8 * i
                                if x < width and y < height:
                                    key = (ty + 8 * i, tx)
                                    assert key not in written
                                    written[key] = (x, y)
                    for ty in range(8):
                        for tx in range(32):
                            for i in range(4):
                                x, y = bx * 32 + ty + 8 * i, by * 32 + tx
                                if x < width and y < height:
                                    key = (tx, ty + 8 * i)
                                    assert written[key] == (x, y)
                                    assert key not in consumed
                                    consumed.add(key)
                    assert consumed == written.keys()
                    tiles += 1
            # Zero and self-pairs retain the existing arithmetic.
            d = r if inverse else l
            other = l if inverse else r
            owners = {1, max(1, d // 3), max(1, (d - 1) // 2)}
            for k in owners:
                if not (0 < k <= d // 2) or 2 * k == d:
                    continue
                for t in {0, 1, other // 2, other - 1}:
                    x, y = (t, k) if inverse else (k, t)
                    w = cmath.exp(-2j * math.pi * x * y / n)
                    short = cmath.exp(-1j * math.pi * t / other)
                    reflected = short * w.conjugate()
                    idx = x * (r - y) if inverse else (l - x) * y
                    expected = cmath.exp(-2j * math.pi * idx / n)
                    error = abs(reflected - expected)
                    max_error = max(max_error, error)
                    assert error < 2e-12
                    phases += 1
        for f, count, m in [(l, r, int(row['first_rows_per_block'] or 0)),
                            (r, l, int(row['last_rows_per_block']))]:
            if m <= 0:
                continue  # Recursive first stage has no ordinary RR shape.
            for base in {0, ((count - 1) // m) * m}:
                for endpoint in (False, True):
                    got = set()
                    for task in range(f * m):
                        slot, j = task % m, task // m
                        transform = base + slot
                        if transform >= count or (endpoint and transform == 0):
                            continue
                        address = slot * f + j
                        assert address not in got
                        got.add(address)
                    expected = {slot * f + j for slot in range(min(m, count - base))
                                if not endpoint or base + slot != 0 for j in range(f)}
                    assert got == expected
                    ios += 1
    return dict(sizes=len(rows), tile_checks=tiles, boundary_io_checks=ios,
                paired_phase_checks=phases, max_phase_absolute_error=max_error,
                gpu_validation='not run')


if __name__ == '__main__':
    print(json.dumps(check(sys.argv[1]), indent=2))
