"""Check the penultimate LDS permutation and terminal addresses for each admitted tile and tail."""
import json
from pathlib import Path


def check(shape):
    n, tpt, tile, factors = (shape[k] for k in ("n", "tpt", "largest_clean_tile", "factors"))
    previous, last = factors[-2:]
    prefix = n // previous // last
    lds = [None] * (n * tile)
    for tid in range(tile * tpt):
        row, lane = divmod(tid, tpt)
        for i in range(lane, n // previous, tpt):
            for j in range(previous):
                k = (i // prefix) * previous * prefix + i % prefix + j * prefix
                addr = k * tile + row
                assert lds[addr] is None
                lds[addr] = (row, k)
    assert all(v is not None for v in lds)
    reads = set()
    checked = 0
    for valid in range(1, tile + 1):
        # Put the partial group after a full group so a wrong output pitch is visible.
        total_rows = tile + valid
        dest = set()
        for tid in range(tile * tpt):
            lane, row = divmod(tid, tile)
            for i in range(lane, n // last, tpt):
                for j in range(last):
                    k = i + j * (n // last)
                    addr = k * tile + row
                    assert lds[addr] == (row, k)
                    reads.add(addr)
                    if row < valid:
                        at = k * total_rows + tile + row
                        assert 0 <= at < total_rows * n and at not in dest
                        dest.add(at)
        assert dest == {k * total_rows + tile + r for k in range(n) for r in range(valid)}
        checked += len(dest)
    assert len(reads) == n * tile
    return dict(n=n, tpt=tpt, tile_rows=tile, tails_verified=tile, addresses_checked=checked)


if __name__ == "__main__":
    rec = Path(__file__).resolve().parent
    shapes = json.loads((rec / "row-resource-survey.json").read_text())["rows"]
    checked = [check(s) for s in shapes if s["largest_clean_tile"]]
    (rec / "mapping-check.json").write_text(json.dumps(checked, indent=2) + "\n")
    print(len(checked), sum(c["tails_verified"] for c in checked), sum(c["addresses_checked"] for c in checked))
