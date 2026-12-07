"""Paired seed audit of the UNCHANGED BOFL benchmark, not a tuning driver.

Default: seeds 2027..2046, Config defaults except seed, fixed split_seed=711.
The output directory must be new. Each seed runs the existing CLI in a separate
single-threaded process. A failed seed stops execution; no replacement seed,
partial arm, missing job or failed client silently becomes a successful result.

Intervals resample whole seeds, never individual updates or clients. They are
approximate, conditional on this reused cache/fixed split, and not simultaneous
or multiplicity-adjusted. No hypothesis-test/significance claim is produced.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")
import numpy as np

from experiments.bofl_benchmark import ARMS, CACHE, CACHE_SHA256, ROOT, Config, make_schedule, sha256
from experiments.bofl_plots import read_bundle

DEFAULT_SEEDS = tuple(range(2027, 2047))
THREADS = {name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
SOURCES = ("experiments/bofl_benchmark.py", "experiments/privacy_reference.py",
           "experiments/bofl_plots.py", "experiments/bofl_multiseed.py")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    # Replace only our own new report, never an existing reference bundle.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def extract_seed(trace):
    """Validate complete accounting and pairing before deriving any metrics."""
    config = Config(**trace["config"])
    if asdict(config) != asdict(Config(seed=config.seed)):
        raise ValueError("Only the experiment seed may differ from the reference configuration")
    schedule = trace["schedule"]
    if schedule != make_schedule(config):
        raise ValueError("Schedule differs from the declared seeded configuration")
    jobs = {job["job_id"]: job for job in schedule}
    expected = config.rounds * config.buffer_size
    if len(jobs) != expected or set(jobs) != set(range(expected)):
        raise ValueError("Missing or duplicate scheduled jobs")
    dataset = trace["dataset"]
    if dataset["cache_sha256"] != CACHE_SHA256:
        raise ValueError("Unexpected cache")
    train, val, test, warm = [set(dataset[key]) for key in
                             ("train_indices", "validation_indices", "test_indices", "warm_start_indices")]
    partitions = dataset["client_partitions"]
    flattened = [row for part in partitions for row in part]
    if (train & val or train & test or val & test or train | val | test != set(range(4952))
            or len(flattened) != len(set(flattened)) or set(flattened) & warm
            or set(flattened) | warm != train or len(partitions) != config.clients):
        raise ValueError("Invalid split/partition accounting")
    if [arm["arm"] for arm in trace["arms"]] != list(ARMS):
        raise ValueError("Missing, duplicate or reordered arms")
    rows, client_rows, common_samples = [], [], None
    for arm in trace["arms"]:
        events, rounds = arm["events"], arm["rounds"]
        gated = arm["arm"] == ARMS[2]
        ids = [event["job_id"] for event in events]
        if len(ids) != expected or len(set(ids)) != expected or set(ids) != set(jobs):
            raise ValueError("Missing or duplicate arrived updates")
        samples = {}
        for event in events:
            job = jobs[event["job_id"]]
            if any(event[key] != value for key, value in job.items()):
                raise ValueError("Event differs from scheduled job/attack identity")
            if type(event["accepted"]) is not bool or event["staleness"] < 0:
                raise ValueError("Invalid admission or staleness")
            if event["accepted"] != (event["effective_aggregation_coefficient"] > 0):
                raise ValueError("Admission/coefficient disagreement")
            if event["staleness"] != event["server_round"] - 1 - event["base_server_step"]:
                raise ValueError("Staleness accounting disagrees")
            samples[event["job_id"]] = (event["num_samples"], event["sample_indices_sha256"])
        if common_samples is None:
            common_samples = samples
        elif samples != common_samples:
            raise ValueError("Arms did not receive paired batches")
        steps = config.rounds if gated else expected
        if len(rounds) != steps or rounds[-1]["arrivals_processed"] != expected:
            raise ValueError("Incomplete aggregation rounds")
        if sum(point["aggregation_size"] for point in rounds) != expected:
            raise ValueError("Buffered arrivals disappeared")
        for number, point in enumerate(rounds, 1):
            cohort = [event for event in events if event["server_round"] == number]
            size = config.buffer_size if gated else 1
            if (point["round"] != number or point["aggregation_size"] != size or len(cohort) != size
                    or point["admitted"] != sum(event["accepted"] for event in cohort)):
                raise ValueError("Aggregation/admission counts disagree")
        attack = [event for event in events if event["attack"] != "honest"]
        honest = [event for event in events if event["attack"] == "honest"]
        ar, hr = sum(not event["accepted"] for event in attack), sum(not event["accepted"] for event in honest)
        if not attack or not honest:
            raise ValueError("Expected both malicious and honest submissions")
        metrics = arm["metrics"]
        for name, value in (("attack_rejection_rate_tpr", ar / len(attack)),
                            ("honest_false_rejection_rate_fpr", hr / len(honest))):
            if metrics[name] != value:
                raise ValueError("Incorrect admission-rate denominator")
        if metrics["seed"] != config.seed or metrics["arm"] != arm["arm"]:
            raise ValueError("Metric identity mismatch")
        for name, value in (("test_accuracy", rounds[-1]["test"]["accuracy"]),
                            ("test_macro_f1", rounds[-1]["test"]["macro_f1"]),
                            ("final_val_loss", rounds[-1]["validation"]["loss"])):
            if metrics[name] != value:
                raise ValueError("Final metrics differ from final recorded round")
        stale = [event for event in events if event["staleness"] > 0]
        accepted_clients = {event["client_id"] for event in events if event["accepted"]}
        row = dict(metrics, updates_scheduled=expected, updates_arrived=len(events),
                   malicious_updates_submitted=len(attack), malicious_updates_rejected=ar,
                   malicious_updates_accepted=len(attack)-ar, honest_updates_submitted=len(honest),
                   honest_updates_rejected=hr, honest_updates_accepted=len(honest)-hr,
                   honest_acceptance_rate=1-hr/len(honest), total_acceptance_rate=1-(ar+hr)/expected,
                   total_updates_rejected=ar+hr, completed_aggregations=len(rounds),
                   aggregations_with_admitted_updates=sum(point["admitted"] > 0 for point in rounds),
                   zero_admission_aggregations=sum(point["admitted"] == 0 for point in rounds),
                   aggregate_validation_rejected_buffers=sum(point["aggregate_validation_rejected"] for point in rounds),
                   buffered_updates=expected if gated else 0, completed_buffers=len(rounds) if gated else 0,
                   stale_updates=len(stale), stale_updates_rejected=sum(not event["accepted"] for event in stale),
                   stale_updates_attenuated=sum(event["staleness_weight"] < 1 for event in stale),
                   mean_staleness_server_updates=float(np.mean([event["staleness"] for event in events])),
                   max_staleness_server_updates=max(event["staleness"] for event in events),
                   mean_buffer_wait_ticks=float(np.mean([event["buffer_wait_ticks"] for event in events])),
                   max_buffer_wait_ticks=max(event["buffer_wait_ticks"] for event in events),
                   clients_scheduled=len({job["client_id"] for job in schedule}),
                   clients_with_arrivals=len({event["client_id"] for event in events}),
                   clients_with_admitted_updates=len(accepted_clients),
                   failed_clients=0, excluded_clients=0, failed_jobs=0, missing_updates=0)
        for kind in ("alie", "scaling", "sign_flip"):
            group = [event for event in attack if event["attack"] == kind]
            row[kind + "_submitted"] = len(group)
            row[kind + "_rejected"] = sum(not event["accepted"] for event in group)
        if not all(np.isfinite(value) for key, value in row.items() if key != "arm"):
            raise ValueError("Non-finite seed metric")
        rows.append(row)
        for cid, counts in enumerate(dataset["client_class_counts"]):
            group = [event for event in events if event["client_id"] == cid]
            client_rows.append({"seed": config.seed, "arm": arm["arm"], "client_id": cid,
                                "malicious": any(event["attack"] != "honest" for event in group),
                                "submitted": len(group), "rejected": sum(not event["accepted"] for event in group),
                                "accepted": sum(event["accepted"] for event in group),
                                "partition_class_counts": json.dumps(counts, separators=(",", ":"))})
    fixed = {key: dataset[key] for key in ("cache_sha256", "train_indices", "validation_indices",
                                         "test_indices", "warm_start_indices", "standardization_sha256")}
    fixed["W0_sha256"] = trace["model"]["W0_sha256"]
    return rows, client_rows, digest_json(fixed)


def summarize(rows, *, resamples=50000, bootstrap_seed=7112026):
    """Percentile intervals for seed means and paired seed differences."""
    if resamples < 1000 or bootstrap_seed < 0:
        raise ValueError("Need >=1000 bootstrap resamples and a nonnegative analysis seed")
    indexed = {(row["seed"], row["arm"]): row for row in rows}
    seeds = sorted({row["seed"] for row in rows})
    if len(indexed) != len(rows) or any((seed, arm) not in indexed for seed in seeds for arm in ARMS):
        raise ValueError("Statistics require unique complete paired seeds")
    if not seeds:
        return {"completed_seeds": [], "arm_statistics": [], "paired_comparisons": []}
    columns = [key for key in rows[0] if key not in {"arm", "seed"}]
    indices = np.random.default_rng(bootstrap_seed).integers(0, len(seeds), size=(resamples, len(seeds)))

    def describe(values):
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite statistical input")
        interval = np.quantile(values[indices].mean(axis=1), [.025, .975]) if len(values) > 1 else [None, None]
        return {"n_seeds": len(values), "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else None,
                "ci95_low": float(interval[0]) if interval[0] is not None else None,
                "ci95_high": float(interval[1]) if interval[1] is not None else None,
                "min": float(values.min()), "max": float(values.max())}

    statistics, paired = [], []
    for key in columns:
        values = {arm: np.asarray([indexed[seed, arm][key] for seed in seeds]) for arm in ARMS}
        for arm in ARMS:
            statistics.append({"arm": arm, "metric": key, **describe(values[arm])})
        for left, right in ((ARMS[2], ARMS[0]), (ARMS[2], ARMS[1]), (ARMS[1], ARMS[0])):
            difference = values[left] - values[right]
            paired.append({"left": left, "right": right, "metric": key, **describe(difference),
                           "positive_differences": int(np.sum(difference > 0)),
                           "zero_differences": int(np.sum(difference == 0)),
                           "negative_differences": int(np.sum(difference < 0))})
    return {"completed_seeds": seeds, "arm_statistics": statistics, "paired_comparisons": paired}


def run_matrix(output, seeds=DEFAULT_SEEDS, *, resamples=50000, bootstrap_seed=7112026, timeout=120, command=None):
    seeds, output = list(seeds), Path(output).resolve()
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Declare at least two distinct nonnegative seeds")
    if resamples < 1000 or bootstrap_seed < 0 or timeout <= 0:
        raise ValueError("Invalid analysis/timeout configuration")
    for protected in (ROOT / "server", ROOT / "android", ROOT / "docs", ROOT / ".git"):
        if output == protected or protected in output.parents:
            raise ValueError("Never write an experiment into source/model/history directories")
    if sha256(CACHE) != CACHE_SHA256:
        raise ValueError("Unexpected cache; stop rather than silently change the protocol")
    git = lambda *args: subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()
    source_hashes = {name: sha256(ROOT / name) for name in SOURCES}
    environment = io.StringIO()
    with redirect_stdout(environment):
        np.show_config()
    manifest = {
        "schema_version": 1, "purpose": "Paired seed sensitivity of the existing cached-feature protocol; not independent gallery validation",
        "status": "running", "started_utc": utc_now(), "ended_utc": None,
        "command": command, "git_commit": git("rev-parse", "HEAD"),
        "working_tree_status_before_run": git("status", "--porcelain"),
        "tracked_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD", "--binary"], cwd=ROOT)).hexdigest(),
        "source_sha256": source_hashes, "cache_path": "server/models/validation_features.npz", "cache_sha256": CACHE_SHA256,
        "seeds_planned": seeds, "configuration_except_seed": {key: value for key, value in asdict(Config()).items() if key != "seed"},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "dependencies": dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions())),
                        "numpy_build": environment.getvalue(), "child_blas_threads": THREADS},
        "statistics": {"unit": "one complete seed, conditional on the fixed cache/split/warm-start",
                       "interval": "95% percentile bootstrap of seed means; matching seeds resampled jointly for paired differences",
                       "resamples": resamples, "bootstrap_seed": bootstrap_seed, "sample_std_ddof": 1,
                       "multiplicity_adjusted": False, "p_values_or_significance_claims": False},
        "definitions": {
            "admission_rates": "Finally rejected/submitted for each true update type; aggregate rollbacks included",
            "buffered_updates": "Arrivals entering a BOFL buffer; zero for immediate baselines",
            "completed_aggregations": "Logical server updates, including zero-admission/no-op flushes; not epochs",
            "staleness": "Arm-specific server-update units, not comparable elapsed-time units; stale baselines averaged, not discarded",
            "failures": "Complete schedule required; seed failure stops the matrix, retains logs, and excludes the whole paired seed explicitly",
            "per_client": "Nested within a seed; per_client.csv is descriptive, not independent statistical replicates",
            "runtime": "Per-seed subprocess wall time for all three arms plus loading/writing; no per-arm timing is available"},
        "limitations": ["Only 20 seeds are planned; intervals are approximate, unadjusted and not population/generalization guarantees",
                        "Fixed split_seed=711 and deterministic warm-start do not measure dataset/split uncertainty",
                        "Incomplete image/group/preprocessing provenance; source-training overlap and near duplicates remain unknown",
                        "Cache has prior selection use; test curves are not fresh independent validation",
                        "Oracle-assisted ALIE uses recent honest noisy updates, unavailable to a less-informed attacker",
                        "Arms differ in several mechanisms, so paired differences are not a causal gate ablation",
                        "Public seeded noise/diagnostics are not a private release or secure aggregation"],
        "runs": [{"seed": seed, "status": "not_run"} for seed in seeds],
    }
    # No exist_ok: never overwrite a previous matrix, even after a failure.
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = output / "manifest.json"
    write_json(manifest_path, manifest)
    start = time.perf_counter()
    rows, clients, anchor = [], [], None
    try:
        for record in manifest["runs"]:
            seed = record["seed"]
            directory = output / f"seed_{seed}"
            directory.mkdir()
            arguments = [sys.executable, "-m", "experiments.bofl_benchmark", "--seed", str(seed), "--output-dir", str(directory)]
            record.update(status="running", started_utc=utc_now(), command=arguments)
            write_json(manifest_path, manifest)
            tick = time.perf_counter()
            try:
                result = subprocess.run(arguments, cwd=ROOT, env=os.environ | THREADS | {"PYTHONDONTWRITEBYTECODE": "1"},
                                        text=True, capture_output=True, timeout=timeout)
                (directory / "stdout.txt").write_text(result.stdout, encoding="utf-8")
                (directory / "stderr.txt").write_text(result.stderr, encoding="utf-8")
                record["returncode"] = result.returncode
                if result.returncode:
                    raise RuntimeError(f"Benchmark exited with code {result.returncode}; inspect seed logs")
                trace_path = directory / "bofl_trace.json"
                _, trace = read_bundle(directory / "bofl_ablation_metrics.csv", trace_path)
                if trace["config"]["seed"] != seed or trace["source_sha256"] != {name: source_hashes[name] for name in SOURCES[:3]}:
                    raise ValueError("Seed/source identity changed")
                seed_rows, seed_clients, fixed = extract_seed(trace)
                if anchor is not None and fixed != anchor:
                    raise ValueError("Fixed split, normalization or warm-start changed across seeds")
                if {name: sha256(ROOT / name) for name in SOURCES} != source_hashes or sha256(CACHE) != CACHE_SHA256:
                    raise ValueError("Source/cache changed during execution")
                anchor = fixed
                record.update(status="completed", fixed_data_and_W0_sha256=fixed,
                              artifacts={name: sha256(directory / name) for name in ("bofl_trace.json", "bofl_ablation_metrics.csv")})
                rows.extend(seed_rows)
                clients.extend(seed_clients)
            except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, subprocess.TimeoutExpired) as exc:
                if isinstance(exc, subprocess.TimeoutExpired):
                    for name, value in (("stdout", exc.stdout), ("stderr", exc.stderr)):
                        text = value.decode(errors="replace") if isinstance(value, bytes) else value or ""
                        (directory / f"{name}.txt").write_text(text, encoding="utf-8")
                record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            finally:
                record.update(ended_utc=utc_now(), elapsed_seconds=time.perf_counter()-tick)
                write_json(manifest_path, manifest)
            print(f"seed {seed}: {record['status']} ({record['elapsed_seconds']:.2f}s)", flush=True)
            if record["status"] != "completed":
                break
        analysis = summarize(rows, resamples=resamples, bootstrap_seed=bootstrap_seed)
        write_csv(output / "per_seed.csv", rows)
        write_csv(output / "per_client.csv", clients)
        write_csv(output / "summary.csv", analysis["arm_statistics"])
        write_csv(output / "paired_comparisons.csv", analysis["paired_comparisons"])
        write_json(output / "statistics.json", analysis)
        manifest["status"] = "completed" if len(analysis["completed_seeds"]) == len(seeds) else "incomplete"
    except BaseException:
        manifest["status"] = "interrupted_or_reporting_failed"
        raise
    finally:
        manifest.update(ended_utc=utc_now(), elapsed_seconds=time.perf_counter()-start,
                        seeds_completed=[r["seed"] for r in manifest["runs"] if r["status"] == "completed"],
                        seeds_failed=[r["seed"] for r in manifest["runs"] if r["status"] == "failed"],
                        seeds_not_completed=[r["seed"] for r in manifest["runs"] if r["status"] != "completed"])
        if platform.system() == "Linux":
            import resource
            children = resource.getrusage(resource.RUSAGE_CHILDREN)
            manifest["resources"] = {"peak_child_rss_kib": children.ru_maxrss,
                                     "children_cpu_seconds": children.ru_utime + children.ru_stime,
                                     "parent_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                     "note": "Process-level high-water marks for the whole matrix, not per-arm memory"}
        write_json(manifest_path, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True, help="A new directory; never the existing reference results")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--bootstrap-resamples", type=int, default=50000)
    parser.add_argument("--bootstrap-seed", type=int, default=7112026)
    parser.add_argument("--timeout-seconds", type=float, default=120)
    args = parser.parse_args()
    try:
        manifest = run_matrix(args.output_dir, args.seeds, resamples=args.bootstrap_resamples,
                              bootstrap_seed=args.bootstrap_seed, timeout=args.timeout_seconds,
                              command=[sys.executable, "-m", "experiments.bofl_multiseed", *sys.argv[1:]])
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Matrix {manifest['status']}: {len(manifest['seeds_completed'])}/{len(manifest['seeds_planned'])} seeds. {args.output_dir}")
    if manifest["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
