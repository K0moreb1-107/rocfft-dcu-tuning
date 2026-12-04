import csv, json, math, pathlib, re
from collections import Counter, defaultdict

a800_path = pathlib.Path("/public/home/zhangkewei/zr/results/reference/a100/test_fft_261012/medians.csv")
plans_path = pathlib.Path("/public/home/zhangkewei/zr/experiments/EXP-142/artifacts/preflight/smooth-spill-audit-20261125/plans.tsv")
out_dir = pathlib.Path("/public/home/zhangkewei/zr/experiments/EXP-143/records")
out_dir.mkdir(parents=True, exist_ok=True)

a800 = {}
with a800_path.open() as f:
    for r in csv.DictReader(f):
        if r["func"] in ("d2z_1d", "z2d_1d"):
            a800[(int(r["N"]), r["func"][:3])] = float(r["median_ms"])

plans = {}
cur = None
with plans_path.open() as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if parts[0] == "P":
            cur = (int(parts[1]), parts[2])
            plans[cur] = []
        elif parts[0] == "K" and cur is not None:
            plans[cur].append(parts[-1])

def parse_sbrr(k):
    m = re.search(r"len_(\d+)_factors_([0-9_]+)_wgs_(\d+)_tpt_(\d+)", k)
    if not m:
        return None
    length = int(m.group(1))
    factors = [int(x) for x in m.group(2).split("_")]
    wgs = int(m.group(3))
    tpt = int(m.group(4))
    return dict(length=length, factors=factors, wgs=wgs, tpt=tpt, tpb=wgs // tpt,
                half="_halfLds_" in k, dir="_dirReg" in k)

def role8_eligible(k):
    if "trtrt_real_v1_role8" not in k or "_sbrr" not in k:
        return None
    info = parse_sbrr(k)
    if not info:
        return None
    # Note: in EXP-142 v4, L=480 changed from wgs=120 to wgs=64/tpt=16, so exclude L=480 from static wgs>64 assumption
    if info["length"] == 480:
        return None
    if info["half"] and info["dir"] and len(info["factors"]) > 1 and info["wgs"] > 64 and info["tpt"] > 1 and info["wgs"] % info["tpt"] == 0 and info["tpb"] > 1:
        return info
    return None

def expected_after_exp143(k):
    if role8_eligible(k):
        return k.replace("_trtrt_real_v1_role8", "_interleaved_first_pass_trtrt_real_v1_role8")
    return k

role8_cases = []      # (N, op, tpb, L, R, rows_aligned, has_a800, ks)
role8_small_ctrl = [] # wgs<=64 negative controls
cc_cases = defaultdict(list) # variant -> [(N, op, has_a800, ks)]
aligned_cases = []    # (N, op, has_a800, ks)
trtrt_ctrl = []       # non-role8 TRTRT_T controls with a800

for (n, op), ks in plans.items():
    if op not in ("d2z", "z2d") or n % 2 != 0:
        continue
    has_a800 = (n, op) in a800
    r8_hit = None
    r8_ctrl = False
    cc_tags = []
    has_aligned_tr = False
    has_tr8_t = False
    for k in ks:
        info = role8_eligible(k)
        if info:
            m = re.search(r"_L(\d+)_R(\d+)", k)
            L, R = int(m.group(1)), int(m.group(2))
            r8_hit = (info["tpb"], L, R, (R % info["tpb"] == 0))
        elif "trtrt_real_v1_role8" in k and "_sbrr" in k and "len_480_" not in k:
            info2 = parse_sbrr(k)
            if info2 and info2["wgs"] <= 64 and info2["tpb"] > 1 and info2["half"] and info2["dir"]:
                r8_ctrl = True
        if "cc_local_v6" in k:
            if "role6" in k:
                cc_tags.append("role6_sc" if "scalar_exchange" in k else "role6_cx")
            elif "role7" in k:
                cc_tags.append("role7")
            elif "role5" in k:
                cc_tags.append("role5_reg" if k.endswith("_reg") else "role5_lds")
            elif "role11" in k:
                cc_tags.append("role11")
        if "transpose_rtc" in k and "trtrt_real_v1" in k and "_aligned_" in k:
            has_aligned_tr = True
        if "transpose_rtc" in k and "trtrt_real_v1_role8" in k:
            has_tr8_t = True

    if r8_hit:
        role8_cases.append((n, op, r8_hit[0], r8_hit[1], r8_hit[2], r8_hit[3], has_a800, ks))
    elif r8_ctrl:
        role8_small_ctrl.append((n, op, has_a800, ks))
    if cc_tags:
        for t in cc_tags:
            cc_cases[t].append((n, op, has_a800, ks))
    if has_aligned_tr and not r8_hit:
        aligned_cases.append((n, op, has_a800, ks))
    if has_tr8_t and has_a800 and not cc_tags:
        trtrt_ctrl.append((n, op, has_a800, ks))

print(f"role8 eligible (excl L=480): {len(role8_cases)}, with A800: {sum(1 for x in role8_cases if x[6])}")
print("role8 with A800 details:", [(x[0], x[1], x[2], x[3], x[4]) for x in role8_cases if x[6]])
print("role8 by tpb:", sorted(Counter((x[1], x[2]) for x in role8_cases).items()))
print("cc_cases A800 counts:", {k: sum(1 for x in v if x[2]) for k, v in cc_cases.items()}, "total:", {k: len(v) for k, v in cc_cases.items()})
print("aligned_cases A800:", sum(1 for x in aligned_cases if x[2]), "total:", len(aligned_cases))
print("trtrt_ctrl with A800:", len(trtrt_ctrl))

# ---- 1. Build Validation Matrix ----
# Smoke: 1 d2z role8, 1 z2d role8, 1 cc_local_v6
r8_sorted = sorted(role8_cases)
val_selected = {}
def add_val(n, op, ks, tag):
    val_selected[(n, op)] = (ks, tag)

# Pick every tpb bucket (both aligned R%tpb==0 and unaligned R%tpb!=0) for both d2z & z2d
by_tpb_op = defaultdict(list)
for x in r8_sorted:
    by_tpb_op[(x[1], x[2], x[5])].append(x)

for (op, tpb, rem0), items in sorted(by_tpb_op.items()):
    # prefer A800 first, else smallest & largest in bucket
    items_pref = sorted(items, key=lambda x: (0 if x[6] else 1, x[0]))
    add_val(items_pref[0][0], op, items_pref[0][7], f"role8_{op}_tpb{tpb}_rem0={rem0}")
    if len(items_pref) > 1:
        add_val(items_pref[-1][0], op, items_pref[-1][7], f"role8_{op}_tpb{tpb}_rem0={rem0}_hi")

# Add wgs<=64 negative controls (2 d2z, 2 z2d)
for x in sorted(role8_small_ctrl)[:4]:
    add_val(x[0], x[1], x[3], "role8_wgs64_neg_ctrl")

# Add cc_local_v6 variants (both d2z role6/7 sc/cx and z2d role5 reg/lds + role11)
for tag, items in sorted(cc_cases.items()):
    items_pref = sorted(items, key=lambda x: (0 if x[2] else 1, x[0]))
    for x in items_pref[:3]:
        add_val(x[0], x[1], x[3], f"cc_{tag}")

# Add trtrt _aligned cases
for x in sorted(aligned_cases, key=lambda x: (0 if x[2] else 1, x[0]))[:6]:
    add_val(x[0], x[1], x[3], "trtrt_aligned")

smoke_list = []
smoke_keys = set()
for pick_op in ("d2z", "z2d"):
    for (n, op), (ks, tag) in sorted(val_selected.items()):
        if tag.startswith(f"role8_{pick_op}"):
            smoke_list.append({"N": n, "func": f"{op}_1d", "expected_kernels": sorted(expected_after_exp143(k) for k in ks)})
            smoke_keys.add((n, op))
            break
for (n, op), (ks, tag) in sorted(val_selected.items()):
    if tag.startswith("cc_"):
        smoke_list.append({"N": n, "func": f"{op}_1d", "expected_kernels": sorted(expected_after_exp143(k) for k in ks)})
        smoke_keys.add((n, op))
        break

val_cases_list = []
for (n, op), (ks, tag) in sorted(val_selected.items()):
    if (n, op) in smoke_keys:
        continue
    val_cases_list.append({"N": n, "func": f"{op}_1d", "expected_kernels": sorted(expected_after_exp143(k) for k in ks), "group": tag})

val_matrix = {
    "smoke": smoke_list,
    "cases": val_cases_list,
    "notes": "EXP143 validation covering all role8 tpb buckets (aligned and partial-tail rows), wgs<=64 negative control, all cc_local_v6 variants, and trtrt _aligned."
}
(out_dir / "validation-matrix.json").write_text(json.dumps(val_matrix, indent=2) + "\n")
print(f"Wrote validation-matrix.json: smoke={len(smoke_list)}, cases={len(val_cases_list)}")

# ---- 2. Build Performance Benchmark Cases (60-80 cases) ----
perf_selected = {} # (N, op) -> meta dict
def add_perf(n, op, group, extra=None):
    if (n, op) in perf_selected:
        return
    meta = {"N": n, "func": f"{op}_1d", "group": group, "has_a800": (n, op) in a800, "a800_ms": a800.get((n, op))}
    if extra:
        meta.update(extra)
    perf_selected[(n, op)] = meta

# 2a. Include ALL role8 eligible cases that have A800 data (paired if partner also eligible)
r8_map = {(x[0], x[1]): x for x in role8_cases}
for x in sorted(role8_cases):
    if x[6]:
        add_perf(x[0], x[1], "role8_interleaved", {"tpb": x[2], "L": x[3], "R": x[4], "rows_aligned": x[5], "source": "a800"})
        # also add symmetric op (d2z/z2d) for paired comparison
        other_op = "z2d" if x[1] == "d2z" else "d2z"
        if (x[0], other_op) in r8_map:
            ox = r8_map[(x[0], other_op)]
            add_perf(ox[0], ox[1], "role8_interleaved", {"tpb": ox[2], "L": ox[3], "R": ox[4], "rows_aligned": ox[5], "source": "paired_with_a800"})

# Known asymmetry showcase lengths from audit
for n in [424830, 687820, 642600, 1647086]:
    for op in ("d2z", "z2d"):
        if (n, op) in r8_map:
            x = r8_map[(n, op)]
            add_perf(x[0], x[1], "role8_interleaved", {"tpb": x[2], "L": x[3], "R": x[4], "rows_aligned": x[5], "source": "audit_highlight"})

# Uniformly supplement paired (d2z, z2d) role8 cases across tpb buckets and log(N) up to ~48 role8 cases
def tpb_bucket(tpb):
    if tpb == 4: return "tpb4"
    if tpb == 5: return "tpb5"
    if tpb == 7: return "tpb7"
    return "tpb8+"

paired_n = sorted({n for (n, op) in r8_map if (n, "d2z") in r8_map and (n, "z2d") in r8_map})
buckets = defaultdict(list)
for n in paired_n:
    buckets[tpb_bucket(r8_map[(n, "d2z")][2])].append(n)

target_per_bucket = {"tpb4": 6, "tpb5": 6, "tpb7": 6, "tpb8+": 6} # 24 N * 2 ops = 48 role8 cases total max
for b, items in sorted(buckets.items()):
    already = [n for n in items if (n, "d2z") in perf_selected]
    need = max(0, target_per_bucket[b] - len(already))
    if need > 0:
        avail = [n for n in items if (n, "d2z") not in perf_selected]
        if avail:
            step = max(1, len(avail) // need)
            picks = [avail[min(i * len(avail) // need, len(avail) - 1)] for i in range(need)]
            for n in picks:
                for op in ("d2z", "z2d"):
                    x = r8_map[(n, op)]
                    add_perf(n, op, "role8_interleaved", {"tpb": x[2], "L": x[3], "R": x[4], "rows_aligned": x[5], "source": f"uniform_{b}"})

# 2b. Add ~20 cleanup / control cases (preferring A800 data)
# cc_local_v6 (8 cases)
for tag in ["role6_cx", "role6_sc", "role5_reg", "role5_lds", "role11"]:
    items = sorted(cc_cases[tag], key=lambda x: (0 if x[2] else 1, x[0]))
    picked = 0
    for x in items:
        if (x[0], x[1]) not in perf_selected:
            add_perf(x[0], x[1], f"cc_{tag}", {"source": "a800" if x[2] else "uniform_cc"})
            picked += 1
            if picked >= (2 if tag in ("role6_cx", "role5_reg", "role5_lds") else 1):
                break

# trtrt _aligned (6 cases: prefer A800)
al_picked = 0
for x in sorted(aligned_cases, key=lambda x: (0 if x[2] else 1, x[0])):
    if (x[0], x[1]) not in perf_selected:
        add_perf(x[0], x[1], "trtrt_aligned", {"source": "a800" if x[2] else "uniform_aligned"})
        al_picked += 1
        if al_picked >= 6:
            break

# trtrt non-role8 controls with A800 (6 cases, e.g., 403200/595000/etc.)
ctrl_picked = 0
for x in sorted(trtrt_ctrl, key=lambda x: x[0]):
    if (x[0], x[1]) not in perf_selected:
        add_perf(x[0], x[1], "trtrt_ctrl", {"source": "a800_ctrl"})
        ctrl_picked += 1
        if ctrl_picked >= 6:
            break

perf_list = sorted(perf_selected.values(), key=lambda x: (x["N"], x["func"]))
(out_dir / "perf-cases.json").write_text(json.dumps(perf_list, indent=2) + "\n")
print(f"Wrote perf-cases.json: total={len(perf_list)}, with_a800={sum(1 for x in perf_list if x["has_a800"])}, groups={Counter(x["group"] for x in perf_list)}")
