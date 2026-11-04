"""Reproduce the EXP133 125-size matrix from the retained EXP132 function pool.

Default: print the complete selection JSON without filesystem mutation.
With --out: write selected-geometries.csv and selection.json in that directory.
No library/device execution or GPU task submission is performed.
"""

from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import math
import re

ROOT = Path("/public/home/zhangkewei/zr")
SRC = ROOT / "rocm-libraries-rocm-7.2.2/projects/rocfft/library/src"
POOL_DIR = ROOT / (
    "experiments/EXP-132/artifacts/build/"
    "EXP-132-register-exchange-20261102/library/src/device"
)
OLD_FILE = ROOT / (
    "experiments/EXP-133/records/tasks-20261103/static-geometries.csv"
)
PRIMES = (2, 3, 5, 7, 11, 13, 17)
GEOMETRY_FIELDS = [
    "N", "L", "R", "merge_tr", "merge_rt", "recursive_first", "family",
    "first_rows_per_block", "last_rows_per_block",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    ctor = re.compile(
        r"^kernel = FFTKernel\((true|false), \{([\d,]+)\}, "
        r"(\d+), (\d+), \{(\d+),(\d+)\}, "
        r"(true|false), (true|false), (true|false), "
        r"CS_NONE, 0, 0, \{\}, \{\}\);"
    )
    entry = re.compile(
        r"^insert_default_entry\(FMKey\((\d+), 0, "
        r"rocfft_precision_double, "
        r"(CS_KERNEL_STOCKHAM(?:_BLOCK_[A-Z]+)?), (\w+), "
        r"kernel\.get_kernel_config\(\)\), kernel, .*?, (\d+)\);"
    )

    pool_files = sorted(POOL_DIR.glob("function_pool_init_*.cpp"))
    pool = {}
    for path in pool_files:
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines[:-1]):
            a = ctor.match(line)
            z = entry.match(lines[i + 1])
            if (
                a and z
                and z[2] == "CS_KERNEL_STOCKHAM"
                and z[4] == "65536"
            ):
                n = int(z[1])
                assert n not in pool
                pool[n] = {
                    "N": n,
                    "tpb": int(a[3]),
                    "wgs": int(a[4]),
                    "tpt": int(a[5]),
                    "factors": list(map(int, a[2].split(","))),
                }

    clean = re.sub(
        r"/\*.*?\*/|//[^\n]*", "",
        (SRC / "node_factory.cpp").read_text(),
        flags=re.S,
    )
    block = clean.split(
        "NodeFactory::Map1DLength const NodeFactory::map1DLengthDouble = {", 1
    )[1].split("\n};", 1)[0]
    double_map = {
        int(n): int(c)
        for n, c in re.findall(r"\{(\d+),\s*(\d+)\}", block)
    }
    assert len(pool_files) == 8
    assert len(pool) == 455 and max(pool) == 4096
    assert len(double_map) == 222

    universe = []

    def enumerate_smooth(i, value):
        if i == len(PRIMES):
            if value >= 65536 and value % 2 == 0:
                universe.append(value)
            return
        while value <= 2**24:
            enumerate_smooth(i + 1, value)
            value *= PRIMES[i]

    enumerate_smooth(0, 1)
    assert len(universe) == len(set(universe)) == 11045
    lengths = sorted(pool, reverse=True)

    def search_pool(m, require_both):
        # Mirrors node_factory.cpp::search_pool():
        # descending lengths, begin immediately around sqrt(m).
        root = math.sqrt(m)
        start = next(
            (i for i, x in enumerate(lengths) if x <= int(root)),
            len(lengths) - 1,
        )
        if lengths[start] < root and start > 0:
            start -= 1
        return next(
            (
                x for x in lengths[start:]
                if m % x == 0
                and (not require_both or m // x in pool)
            ),
            0,
        )

    candidates = []
    for n in sorted(universe):
        m = n // 2
        # The parent complex length is always larger than max(pool).
        # Mapped lengths retain their current CC default.
        if m in double_map or m in pool:
            continue

        if m & (m - 1) == 0:
            # Here m > the mapped CC range and m <= 4096**2.
            L = 1 << ((m.bit_length() - 1) // 2)
            R = m // L
        else:
            L = search_pool(m, True)
            if L:
                R = m // L
            else:
                R = search_pool(m, False)
                if R <= 1:
                    continue
                L = m // R

        assert R in pool and n == 2 * L * R
        recursive = L not in pool
        tr = not recursive and pool[L]["tpb"] >= 4
        rt = pool[R]["tpb"] >= 4
        family = (
            "TRTRT-recursive-R1" if recursive
            else f"TRTRT-TR{int(tr)}-RT{int(rt)}"
        )
        candidates.append({
            "N": n,
            "L": L,
            "R": R,
            "merge_tr": tr,
            "merge_rt": rt,
            "recursive_first": recursive,
            "family": family,
            "first_rows_per_block": None if recursive else pool[L]["tpb"],
            "last_rows_per_block": pool[R]["tpb"],
        })

    assert len(candidates) == 10851
    with OLD_FILE.open(encoding="utf-8-sig") as stream:
        old = {int(x["N"]): x for x in csv.DictReader(stream)}
    assert len(old) == 25

    old_rows = []
    for row in candidates:
        if row["N"] not in old:
            continue
        previous = old[row["N"]]
        assert row["family"] == previous["historical_family"]
        assert row["L"] == int(previous["first_fft"])
        assert row["R"] == int(previous["last_fft"])
        assert row["first_rows_per_block"] == (
            int(previous["old_first_rows_per_block"])
            if previous["old_first_rows_per_block"] else None
        )
        assert row["last_rows_per_block"] == int(
            previous["old_last_rows_per_block"]
        )
        old_rows.append(row)
    assert len(old_rows) == 25

    def features(row):
        L, R = row["L"], row["R"]
        first = row["first_rows_per_block"]
        last = row["last_rows_per_block"]
        return {
            f"parity={L % 2}{R % 2}",
            f"L-tile-tail={L % 32 != 0}",
            f"R-tile-tail={R % 32 != 0}",
            f"d2z-owner-tail={(L // 2 + 1) % 32 != 0}",
            f"z2d-owner-tail={(R // 2 + 1) % 32 != 0}",
            f"first-batch-tail={None if first is None else R % first != 0}",
            f"last-batch-tail={L % last != 0}",
            f"first-tpb={first}",
            f"last-tpb={last}",
        }

    selected_new = []
    summaries = []
    for family in sorted({x["family"] for x in candidates}):
        population = [x for x in candidates if x["family"] == family]
        anchors = [x for x in population if x["N"] in old]
        remaining = [x for x in population if x["N"] not in old]
        assert len(anchors) == 5 and len(remaining) >= 20

        available_count = len(remaining)
        seen = set().union(*(features(x) for x in anchors))
        seen_L = {x["L"] for x in anchors}
        seen_R = {x["R"] for x in anchors}
        chosen = []

        for _ in range(20):
            distances = {
                x["N"]: min(
                    abs(math.log2(x["N"] / a["N"]))
                    for a in anchors + chosen
                )
                for x in remaining
            }
            farthest = max(distances.values())
            band = [
                x for x in remaining
                if distances[x["N"]] >= 0.9 * farthest
            ]
            pick = max(
                band,
                key=lambda x: (
                    len(features(x) - seen),
                    int(x["L"] not in seen_L) + int(x["R"] not in seen_R),
                    distances[x["N"]],
                    -x["N"],
                ),
            )
            chosen.append(pick)
            remaining.remove(pick)
            seen |= features(pick)
            seen_L.add(pick["L"])
            seen_R.add(pick["R"])

        selected_new.extend(sorted(chosen, key=lambda x: x["N"]))
        all_features = set().union(*(features(x) for x in population))
        new_population = [x for x in population if x["N"] not in old]
        summaries.append({
            "family": family,
            "candidate_count": len(population),
            "candidate_count_excluding_old": available_count,
            "min_N": min(x["N"] for x in population),
            "max_N": max(x["N"] for x in population),
            "available_new_log2_bins": dict(sorted(Counter(
                int(math.log2(x["N"])) for x in new_population
            ).items())),
            "selected_new_N": sorted(x["N"] for x in chosen),
            "uncovered_features_after_125_selection": sorted(all_features - seen),
        })

    selected_125 = sorted(
        old_rows + selected_new, key=lambda x: (x["family"], x["N"])
    )
    assert len(selected_new) == 100
    assert len(selected_125) == len({x["N"] for x in selected_125}) == 125
    assert Counter(x["family"] for x in selected_125) == {
        family: 25 for family in {x["family"] for x in candidates}
    }

    inputs = [
        SRC / "node_factory.cpp",
        SRC / "fuse_shim.cpp",
        SRC / "tree_node_real.cpp",
        OLD_FILE,
        *pool_files,
    ]
    report = {
        "mode": "CPU static classification; no GPU execution or task submission",
        "candidate_status": (
            "Source/default-pool prediction; actual numerical, plan geometry "
            "and dispatch validation required before timing"
        ),
        "scope": {
            "primes": PRIMES,
            "N_min": 65536,
            "N_max": 2**24,
            "even_only": True,
            "universe_count": len(universe),
            "TRTRT_candidate_count": len(candidates),
            "ordinary_pool_count": len(pool),
            "ordinary_pool_max_length": max(pool),
            "double_CC_map_count": len(double_map),
        },
        "selection_policy": (
            "Each class retains all old 5. Select 20 new sizes. At each step "
            "restrict to candidates whose minimum log2-N distance from the "
            "old/selected anchors is at least 90% of the current maximum. "
            "Within that band prefer new parity/tile/owner/batch-tail/TPB "
            "features, then new L/R values, then larger distance, then smaller N. "
            "No performance results are read."
        ),
        "old_25_exact_geometry_and_class_match": True,
        "geometry_fields": GEOMETRY_FIELDS,
        "input_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in inputs
        },
        "families": summaries,
        "added_geometries": selected_new,
        "selected_geometries": selected_125,
        "N_count": 125,
        "direction_count": 2,
        "version_count": 2,
        "timing_processes": 500,
        "formal_samples": 15000,
    }
    if args.out is None:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        csv_path = args.out / "selected-geometries.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=GEOMETRY_FIELDS)
            writer.writeheader()
            writer.writerows(selected_125)
        json_path = args.out / "selection.json"
        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({
            "N_count": 125,
            "added_N_count": 100,
            "selected_geometries_csv": str(csv_path),
            "selection_json": str(json_path),
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
