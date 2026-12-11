"""Recompute the v3 timing cohorts, anchor sensitivity and matched terminal-stage counters."""
import csv
import hashlib
import json
import math
import re
import statistics as st
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
EXP = OUT.parents[1]
ROOT = EXP.parents[1]
REG = EXP / "records/outer-store-v3-20261209"


def read(path):
    return json.loads(path.read_text())


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    assert int(row["batch"]) == 1
    return row["func"], int(row["N"])


def chunks_and_anchors(timing, name, report):
    chunk_of = {}
    for path in sorted((timing / "chunks" / name).glob("*.in.csv")):
        chunk = path.name.split(".")[0]
        for row in table(path):
            if row["role"] == "case":
                case = key(row)
                assert case not in chunk_of
                chunk_of[case] = chunk
    anchors = table(report / "anchor_drift.csv")
    warnings = {row["chunk_id"] for row in anchors if row["warn"] == "1"}
    return chunk_of, warnings, {
        "observations": len(anchors), "warnings": sum(r["warn"] == "1" for r in anchors),
        "by_anchor": dict(Counter(r["func"] + "/" + r["N"] for r in anchors if r["warn"] == "1")),
        "max_pct": max(float(r["drift_pct"]) for r in anchors), "chunks_with_warning": len(warnings),
    }


def outer_geometry(build, survey):
    # Replay the recorded default double-precision 1D TRTRT factor selection in this window.
    source = subprocess.check_output(["git", "show", build["plan"]["source_identity"]["requested_commit"]
                                      + ":rocm-libraries-rocm-7.2.2/projects/rocfft/library/src/node_factory.cpp"],
                                     cwd=ROOT, text=True)
    factor_text = source.split("map1DLengthTRTRT = {", 1)[1].split("};", 1)[0]
    overrides = {int(n): int(v) for n, v in re.findall(r"\{\s*(\d+)\s*,\s*(\d+)\s*}", re.sub(r"//.*", "", factor_text))}
    pool = set()
    old_build = EXP / "artifacts/build/EXP-145-recursive-layout-v2-build-20261208/library/src/device"
    for filename, digest in survey["table_sha256"].items():
        p = old_build / filename
        assert sha(p) == digest
        for n, lds in re.findall(r"insert_default_entry\(FMKey\((\d+), 0, rocfft_precision_double, CS_KERNEL_STOCKHAM, NONE, [^\n]*?function_maps\), (\d+)\);", p.read_text()):
            if int(lds) <= 65536:
                pool.add(int(n))
    assert pool

    def predict(n):
        if n & (n - 1) == 0:
            return n // (1 << ((n.bit_length() - 1) // 2))
        if n in overrides:
            return n // overrides[n]
        root = math.isqrt(n)
        lower = sorted((v for v in pool if v <= root), reverse=True)
        upper = min((v for v in pool if v > root), default=None)
        scan = ([upper] if upper is not None and lower[0]**2 < n else []) + lower
        for v in scan:
            if n % v == 0 and n // v in pool:
                return n // v
        return next(v for v in scan if n % v == 0)

    return predict


def cohort(group):
    speed = [r["v2_ms"]/r["v3_ms"] for r in group]
    allv2 = sum(r["v2_ms"] for r in group)
    allv3 = sum(r["v3_ms"] for r in group)
    return dict(cases=len(group), v2_over_v3_geo=st.geometric_mean(speed), v2_over_v3_median=st.median(speed),
                v4b_over_v3_geo=st.geometric_mean(r["v4b_ms"]/r["v3_ms"] for r in group),
                official_over_v3_geo=st.geometric_mean(r["official_ms"]/r["v3_ms"] for r in group),
                v2_sum_ms=allv2, v3_sum_ms=allv3, sum_change_pct=100*(allv3/allv2-1),
                v3_lower_time=sum(x>1 for x in speed), down_time_5pct=sum(x>=1/0.95 for x in speed),
                up_time_5pct=sum(x<=1/1.05 for x in speed), up_time_10pct=sum(x<=1/1.10 for x in speed),
                v4b_ge75=sum(r["v4b_a800_pct"]>=75 for r in group), v2_ge75=sum(r["v2_a800_pct"]>=75 for r in group),
                v3_ge75=sum(r["v3_a800_pct"]>=75 for r in group),
                gained=sum(r["v2_a800_pct"]<75<=r["v3_a800_pct"] for r in group),
                lost=sum(r["v3_a800_pct"]<75<=r["v2_a800_pct"] for r in group),
                v3_p75_below_v2_p25=sum(r["v3_p75_ms"]<r["v2_p25_ms"] for r in group),
                v3_p25_above_v2_p75=sum(r["v3_p25_ms"]>r["v2_p75_ms"] for r in group))


def percent(s):
    return float(s.split("(")[0])


def stage_counters(profile, lookup):
    summary = read(profile / "outer-stages.json")["stages"]
    by = defaultdict(list)
    for s in summary:
        by[s["N"],s["arm"],s["direction"]].append(s)
    cases = read(profile / "preregistration.json")["layout_profile"]["cases"]
    rows = []
    for c in cases:
        n = c["N"]
        numeric = lookup[("z2z_1d", n)]
        assert c["outer"] == numeric["outer"] and c["tile_rows"] == numeric["tile"]
        for direction in ("fwd","back"):
            row = dict(N=n, outer=c["outer"], tile=c["tile_rows"], direction=direction,
                       formal_forward_v2_ms=numeric["v2_ms"], formal_forward_v3_ms=numeric["v3_ms"])
            for arm, label in (("previous","v2"),("candidate","v3")):
                dst = profile / f"{n}-z2z_1d" / arm
                general = sorted(read(dst / "general/kernels.json")["kernels"],
                                 key=lambda k:int(k["fields"]["kernel dispatch index"]))
                runs = by[n,arm,direction]
                assert len(runs) == (2 if direction == "fwd" else 1) and len(general)%3 == 0
                kernels = []
                for execution in runs:
                    end = execution["execution"] * (len(general)//3)
                    stage = general[end-len(execution["kernels"]):end]
                    assert [k["name"] for k in stage] == execution["kernels"]
                    kernels.append(stage[0])
                parsed = re.search(r"_wgs_(\d+)_tpt_(\d+)_", kernels[0]["name"])
                row[label+"_wgs"], row[label+"_tpt"] = map(int, parsed.groups())
                row[label+"_stage_dispatches"] = len(runs[0]["kernels"])
                for source, dest in (("duration_us","terminal_us"),("l2_read_bytes_per_element","l2_read_B"),
                                     ("l2_write_bytes_per_element","l2_write_B"),("l2_read_requests_per_element","l2_read_requests"),
                                     ("l2_write_requests_per_element","l2_write_requests")):
                    row[label+"_"+dest] = st.mean(x[source] for x in runs)
                for field, dest in (("vgpr count","row_vgpr"),("scratch size","row_scratch"),("shared memory size","row_lds_B"),
                                    ("shared memory bank conflict","row_bank_conflict_pct"),
                                    ("L1 cache unit is stalled","row_l1_stalled_pct"),
                                    ("L2 cache write unit is stalled","row_l2_write_stalled_pct")):
                    row[label+"_"+dest] = st.mean(percent(k["fields"][field]) for k in kernels)
            rows.append(row)
    return rows


def main():
    registration = read(REG/"submissions.json")
    jobs = registration["jobs"]
    paths = {k:Path(v["run"]) for k,v in jobs.items()}
    for desc in jobs.values():
        for k in ("manifest","receipt"):
            assert sha(Path(desc[k]["path"])) == desc[k]["sha256"]
    timing, validation, counters = (paths[k] for k in ("timing","validation","counters"))
    build = read(paths["build"]/"build-provenance.json")
    validated = read(validation/"outer-store-validation.json")
    accepted = read(validation/"post-build-validation.json")
    profile = read(counters/"layout-profile.json")
    diag = read(counters/"diagnostic-validation.json")
    paired = read(timing/"paired_summary.json")
    prior = paired["prior_candidate"]
    assert all(x["complete"] for x in (build,validated,accepted,profile,diag))
    assert accepted["evidence_sha256"] == sha(validation/"outer-store-validation.json")
    assert profile["libraries"]["candidate"] == prior["candidate_library_sha256"] == accepted["library_sha256"] == build["arm"]["library_sha256"]
    assert prior["previous_library_sha256"] == profile["libraries"]["previous"] == registration["base_validation"]["library_sha256"]
    real_tree = "rocm-libraries-rocm-7.2.2/projects/rocfft"
    trees = [subprocess.check_output(["git","rev-parse",rev+":"+real_tree],cwd=ROOT,text=True).strip()
             for rev in (registration["source_commit"],build["arm"]["source_commit"])]
    assert trees[0] == trees[1]
    survey = read(REG/"row-resource-survey.json")
    shapes = {r["n"]:r for r in survey["rows"]}
    outer = outer_geometry(build,survey)
    history = {int(x["N"]):int(x["columns_per_outer"]) for x in table(EXP/"records/column289-analysis-20261208/column-cases.csv")}
    stable_pair = {key(r):r for r in table(timing/"paired_comparison.csv")}
    prior_pair = {key(r):r for r in table(timing/"prior_candidate/paired_comparison.csv")}
    assert len(stable_pair)==len(prior_pair)==prior["cases"]==5653 and stable_pair.keys()==prior_pair.keys()
    case_chunks, warnings, anchor, arms = {}, {}, {}, {}
    samples = 0
    for name, sub in (("candidate",""),("prior_candidate","prior_candidate"),("previous","previous")):
        arm_dir = timing/sub
        case_chunks[name], warnings[name], anchor[name] = chunks_and_anchors(timing, name, arm_dir)
        arms[name] = {key(row):row for row in table(arm_dir/"comparison.csv")}
        assert arms[name].keys()==stable_pair.keys()==case_chunks[name].keys()
        assert not table(arm_dir/"errors.csv")
        for row in arms[name].values():
            a = json.loads(row["candidate_samples_ms"])
            assert row["check"]=="PASS" and len(a)==20 and all(math.isfinite(x) and x>0 for x in a)
            assert math.isclose(st.median(a),float(row["candidate_median_ms"]),rel_tol=1e-7)
            samples += len(a)
    groups = defaultdict(list)
    cases = []
    for k,r in prior_pair.items():
        func,n = k
        s = stable_pair[k]
        assert r["candidate_median_ms"]==s["candidate_median_ms"] and r["a800_median_ms"]==s["a800_median_ms"]
        window = func=="z2z_1d" and 2**22<=n<2**24
        o = outer(n) if window else 0
        tile = shapes.get(o,{}).get("largest_clean_tile",0)
        case = dict(func=func,N=n,batch=1,outer=o,tile=tile,col289_width=history.get(n,0) if window else 0,
                    v4b_ms=float(s["previous_median_ms"]),v2_ms=float(r["previous_median_ms"]),v3_ms=float(r["candidate_median_ms"]),
                    official_ms=float(r["official_median_ms"]),a800_ms=float(r["a800_median_ms"]),
                    v4b_a800_pct=float(s["previous_a800_percent"]),v2_a800_pct=float(r["previous_a800_percent"]),
                    v3_a800_pct=float(r["candidate_a800_percent"]),v2_over_v3=float(r["speedup_previous"]))
        for arm,label in (("candidate","v3"),("prior_candidate","v2")):
            raw = arms[arm][k]; chunk = case_chunks[arm][k]
            case[label+"_p25_ms"] = float(raw["candidate_p25_ms"])
            case[label+"_p75_ms"] = float(raw["candidate_p75_ms"])
            case[label+"_chunk"] = chunk
            case[label+"_anchor_warn"] = chunk in warnings[arm]
        clean = not (case["v2_anchor_warn"] or case["v3_anchor_warn"])
        labels = ["all","window" if window else "controls"]
        if window:
            labels += ["tile"+str(tile),"matched" if tile else "no_match"]
            if not tile: labels += ["spill_fallback" if o in shapes else "outside_survey"]
            if case["col289_width"]:
                labels += ["col289","col289_v2_fallback" if case["col289_width"] in (8,9,10,15,16) else "col289_v2_kept"]
        for label in labels:
            groups[label].append(case)
            if clean: groups[label+"_clean"].append(case)
        cases.append(case)
    counts = Counter(row["outer"] for row in groups["window"])
    assert all(counts[n]==item["cases"] for n,item in shapes.items())
    assert len(groups["matched"])==2855 and len(groups["tile2"])==2835 and len(groups["tile4"])==20
    cohorts = {k:cohort(g) for k,g in groups.items()}
    a=cohorts["all"]
    assert all(a[k]==prior[j] for k,j in (("v2_ge75","previous_ge75"),("v3_ge75","candidate_ge75"),
                                           ("gained","gained_ge75"),("lost","lost_ge75")))
    assert math.isclose(a["v2_over_v3_geo"],prior["speedup_previous_geomean"],rel_tol=1e-9)
    timing_by_shape=defaultdict(list)
    for row in groups["matched"]: timing_by_shape[row["outer"]].append(row)
    by_shape=[dict(outer=n,tile=shapes[n]["largest_clean_tile"],**cohort(group)) for n,group in sorted(timing_by_shape.items())]
    stage=stage_counters(counters,{(r["func"],r["N"]):r for r in cases})
    nval=validated["smoke"]+validated["cases"]
    result=dict(source=registration["source_commit"],build_commit=build["arm"]["source_commit"],rocfft_tree=trees[0],
                jobs={k:v["job_id"] for k,v in jobs.items()},libraries={"v4b":paired["previous_library_sha256"],
                "v2":prior["previous_library_sha256"],"v3":prior["candidate_library_sha256"]},formal_gpu=paired["gpu"],
                counter_gpu=profile["gpu"],numerical_cases=len(nval),numerical_max=max(v for r in nval for v in r["numerical"].values()),
                captures=len(profile["captures"]),capture_errors=len(profile["errors"]),formal_samples=samples,
                anchor=anchor,cohorts=cohorts,raw={str(f.relative_to(EXP)):sha(f) for f in
                (timing/"paired_summary.json",timing/"paired_comparison.csv",timing/"prior_candidate/paired_comparison.csv",
                 validation/"outer-store-validation.json",counters/"outer-stages.json",counters/"layout-profile.json")})
    write_csv("cases.csv",sorted(cases,key=lambda r:(r["func"],r["N"])))
    write_csv("row-shapes.csv",by_shape)
    write_csv("terminal-stages.csv",stage)
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    for name in ("all","all_clean","matched","matched_clean","no_match","no_match_clean","tile2","tile4","window","controls",
                 "col289","col289_v2_fallback","col289_v2_kept"):
        if name in cohorts:
            x=cohorts[name]
            print(name,*[round(x[k],5) for k in ("cases","v2_over_v3_geo","sum_change_pct","v2_ge75","v3_ge75","up_time_5pct","down_time_5pct")])
    print("anchors",anchor)


if __name__=="__main__":
    main()
