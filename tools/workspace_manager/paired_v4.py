"""Time a validated candidate and the promoted stable rocFFT on one v4 allocation."""
import csv
import json
import math
import os
import socket
import statistics
import subprocess
from decimal import Decimal

from tools.workspace_manager import manager as mgr, revalidate
import run_chunked_v4 as runner
import summarize_v4
import v4_contract as v4


def checked_file(spec):
    path = mgr.inside(spec["path"])
    mgr.require(mgr.common.sha(path) == spec["sha256"], f"Input checksum differs: {path}")
    return path


def inputs(cfg, *, preview):
    spec = cfg["paired_v4"]
    validation_path = checked_file(spec["validation"])
    gate = revalidate.prerequisite(cfg, {"validation_config": str(validation_path),
                                         "validation_job_id": spec["validation_job_id"]},
                                   allow_pending=preview)
    mgr.require(cfg["resources"].get("dependency") == "afterok:" + gate["job_id"]
                and cfg["resources"].get("node_exclusive") is True,
                "Paired timing requires successful validation and an exclusive node")
    promotion = revalidate.read(checked_file(spec["stable_promotion"]))
    stable = promotion["candidate_arm"]
    mgr.require(promotion.get("approved") is True and
                mgr.common.sha(mgr.inside(stable["install"]) / "lib/librocfft.so.0.1") == stable["library_sha256"],
                "Stable installation differs from its promotion")
    checked_file({"path": promotion["full_validation_record"], "sha256": promotion["full_validation_sha256"]})
    official = cfg["arms"]["official"]
    mgr.require(mgr.common.sha(mgr.inside(official["install"]) / "lib/librocfft.so.0.1") == official["library_sha256"],
                "Official installation differs")
    # A completed, promoted arm lets us check the v4 protocol even while the candidate is pending.
    v4.validate_v4_config(dict(cfg, arms={"official": official, "candidate": stable}))
    mgr.require(checked_file(spec["a800_summary"]) == v4.A800_SUMMARY_CSV,
                "The v4 report and the paired comparison must use the same A800 source")
    cases = v4.load_cases_from_config(cfg)
    a800 = summarize_v4.load_a800_medians()
    mgr.require(len(cases) == spec["case_count"] and all(math.isfinite(a800.get(k, 0))
                and a800.get(k, 0) > 0 for k in cases), "A800 timings or case coverage differ")
    prior = None
    if "prior_validation" in spec:
        ref = spec["prior_validation"]
        earlier = revalidate.prerequisite(cfg, {"validation_config": str(checked_file(ref["validation"])),
                                                "validation_job_id": ref["validation_job_id"]})
        accepted = revalidate.verify_acceptance(earlier["paths"], earlier["built"], earlier["command"],
                                                earlier["filename"], earlier["job_id"])
        prior = dict(arm=earlier["built"]["arm"], acceptance=accepted)
    return gate, stable, cases, prior


def plan(task, cfg):
    mgr.require(task == "measure", "Paired v4 is a performance task")
    gate, stable, cases, prior = inputs(cfg, preview=True)
    official = cfg["arms"]["official"]
    archive = runner.load_official_archive(mgr.inside(cfg["official_archive_dir"]),
                                           expected_lib_sha=official["library_sha256"])
    missing = runner.missing_official_cases(cases, archive)
    per_arm = len(v4.build_chunks(cases))
    arms = dict(official=official, previous=stable, candidate=gate["built"]["arm"])
    if prior:
        arms["prior_candidate"] = prior["arm"]
    timed_arms = len(arms) - 1
    return dict(task=task, policy=v4.POLICY, cases=len(cases), chunks_per_arm=per_arm,
                scheduled_chunk_processes=timed_arms * per_arm + len(v4.build_chunks(missing)),
                additional_processes_on_crash="v4 isolation", official_missing=len(missing),
                timing_warmups=v4.WARMUPS, event_iterations=v4.ITERS,
                event_samples_excluding_anchors_and_official=timed_arms * len(cases) * v4.ITERS,
                arms=arms,
                validation_job=gate["job_id"], node_exclusive=True,
                submission_command=mgr.submission_command(task, cfg))


def case_key(row):
    return row["func"], int(row["N"]), int(row["batch"])


def comparison_index(report, arm):
    with (report / "comparison.csv").open(newline="") as source:
        table = {case_key(row): (row["check"], row["candidate_median_ms"])
                 for row in csv.DictReader(source)}
    with (report / "errors.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            if row["arm"] == arm:
                table[case_key(row)] = (row["check"], "")
    return table


def write_pairs(run, cases, a800, archive, reference_arm="previous"):
    reference_dir = run / reference_arm
    arms = [comparison_index(reference_dir, reference_arm), comparison_index(run, "candidate")]
    counts = dict(previous_pass=0, candidate_pass=0, previous_ge75=0, candidate_ge75=0,
                  gained_ge75=0, lost_ge75=0, both_ge75=0, both_below75=0, unpaired=0)
    speedups = []
    target = (run if reference_arm == "previous" else reference_dir) / "paired_comparison.csv"
    temp = target.with_suffix(".csv.tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("func", "N", "batch", "previous_check", "candidate_check", "a800_median_ms",
                         "previous_median_ms", "candidate_median_ms", "previous_a800_percent",
                         "candidate_a800_percent", "speedup_previous", "improvement_previous_percent",
                         "official_median_ms", "speedup_official", "improvement_official_percent",
                         "threshold_transition"))
        for key in cases:
            a8 = Decimal(str(a800[key]))
            checks, medians, rates, reached = [], [], [], []
            for arm_name, index in zip(("previous", "candidate"), arms):
                check, value = index.get(key, ("MISSING", ""))
                med = Decimal(value) if value and check == "PASS" else None
                valid = med is not None and med.is_finite() and med > 0
                over = valid and 4 * a8 >= 3 * med
                counts[arm_name + "_pass"] += int(valid)
                counts[arm_name + "_ge75"] += int(over)
                checks.append(check)
                medians.append(med if valid else None)
                rates.append(100 * a8 / med if valid else None)
                reached.append(over)
            previous, candidate = medians
            speedup = improvement = None
            transition = "unpaired"
            if previous is not None and candidate is not None:
                speedup = previous / candidate
                improvement = 100 * (previous - candidate) / previous
                speedups.append(float(speedup))
                transition = {(False, False): "both_below75", (False, True): "gained_ge75",
                              (True, False): "lost_ge75", (True, True): "both_ge75"}[tuple(reached)]
            counts[transition] += 1
            official = Decimal(archive[key]["median_ms"]) if key in archive else None
            official_speedup = official_improvement = None
            if official and candidate is not None:
                official_speedup = official / candidate
                official_improvement = 100 * (official - candidate) / official
            values = [a8, *medians, *rates, speedup, improvement, official,
                      official_speedup, official_improvement]
            writer.writerow([*key, *checks, *(format(v, ".12g") if v is not None else "" for v in values),
                             transition])
    temp.replace(target)
    return dict(cases=len(cases), paired=len(speedups), **counts,
                speedup_previous_median=statistics.median(speedups) if speedups else None,
                speedup_previous_geomean=statistics.geometric_mean(speedups) if speedups else None)


def execute(task, cfg):
    mgr.require(task == "measure", "Paired v4 is a performance task")
    gate, stable, cases, prior = inputs(cfg, preview=False)
    acceptance = revalidate.verify_acceptance(gate["paths"], gate["built"], gate["command"],
                                               gate["filename"], gate["job_id"])
    candidate = gate["built"]["arm"]
    resolved = v4.validate_v4_config(dict(cfg, arms=dict(cfg["arms"], candidate=candidate, previous=stable)))
    paths = mgr.claim(cfg, task)
    run = paths["run"]
    job = os.environ["SLURM_JOB_ID"]
    env = runner._clean_base_env()
    identity = checked_file(gate["validation"]["sbrr_validation"]["identity"])

    def gpu_identity():
        gpu = json.loads(subprocess.check_output([str(identity)], env=env, text=True, timeout=60))
        mgr.require(gpu["count"] == 1 and gpu["arch"].split(":")[0] == cfg["gpu_arch"]
                    and len(gpu["uuid"]) == 32 and int(gpu["uuid"], 16) > 0, "Unexpected measurement GPU")
        return gpu

    gpu = gpu_identity()
    allocation = mgr.common.single_gpu_allocation(os.environ)
    mgr.dumps(run / "allocation.json", dict(allocation, gpu=gpu, node=socket.gethostname(), job_id=job))
    references = [("previous", stable)]
    preregistration = dict(resolved, acceptance=acceptance)
    if prior:
        references.insert(0, ("prior_candidate", prior["arm"]))
        preregistration["prior_validation"] = prior
    preregistration["arm_order"] = ["candidate"] + [name for name, _ in references]
    mgr.dumps(run / "preregistration.json", preregistration)
    # The standard entry handles the official archive first, then times the candidate.
    runner.mode_full(resolved, run, env, job)
    archive = runner.load_official_archive(mgr.inside(cfg["official_archive_dir"]),
                                           expected_lib_sha=cfg["arms"]["official"]["library_sha256"])
    for name, arm in references:
        mgr.require(gpu_identity() == gpu, "Measurement device changed before " + name)
        result = runner.run_arm_chunks(arm=name, cases=cases,
                                       binary_path=run / "bin/fft_test_1d_chunked_v4",
                                       install_dir=arm["install"], lib_sha=arm["library_sha256"],
                                       job_id=job, run_dir=run, check_mode="full", base_env=env)
        report = run / name
        report.mkdir()
        summarize_v4.build_summary(report, config=resolved, candidate_rows=result["rows"],
                                   official_map=archive, errors=result["errors"], anchor_drifts=result["drifts"],
                                   extra_meta=dict(measured_arm=name, library_sha256=arm["library_sha256"],
                                                   job_id=job, elapsed_s=result["elapsed_s"]))
    a800 = summarize_v4.load_a800_medians()
    paired = write_pairs(run, cases, a800, archive)
    if prior:
        prior_pairs = write_pairs(run, cases, a800, archive, "prior_candidate")
        paired["prior_candidate"] = dict(prior_pairs, validation=prior["acceptance"],
                                         previous_library_sha256=prior["arm"]["library_sha256"],
                                         candidate_library_sha256=candidate["library_sha256"])
    paired.update(job_id=job, gpu=gpu, previous_library_sha256=stable["library_sha256"],
                  candidate_library_sha256=candidate["library_sha256"], validation=acceptance)
    v4.write_json_atomic(run / "paired_summary.json", paired)
    mgr.require(gpu_identity() == gpu and not paired["unpaired"]
                and not paired.get("prior_candidate", {}).get("unpaired"),
                "GPU changed or some cases failed; see paired_summary.json and the per-arm errors.csv")
