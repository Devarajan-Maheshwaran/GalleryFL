"""Accounting/statistics regressions; arithmetic fixtures are NOT accuracy data."""
import copy
from dataclasses import asdict
import json
import subprocess

import numpy as np
import pytest

from experiments.bofl_benchmark import ARMS, ROOT, Config, load_data, make_schedule, rng_for
from experiments.bofl_multiseed import DEFAULT_SEEDS, extract_seed, run_matrix, summarize


@pytest.fixture
def recorded_trace():
    return json.loads((ROOT / "results/bofl_trace.json").read_text())


def test_recorded_matrix_is_complete_paired_and_trace_derived():
    from experiments.bofl_benchmark import sha256
    from experiments.bofl_plots import read_bundle
    import csv
    directory = ROOT / "results/bofl_multiseed_v1"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["status"] == "completed" and manifest["seeds_completed"] == list(DEFAULT_SEEDS)
    assert manifest["seeds_failed"] == manifest["seeds_not_completed"] == []
    all_rows, all_clients, fixed_ids = [], [], set()
    for run in manifest["runs"]:
        assert run["status"] == "completed"
        seed_dir = directory / f"seed_{run['seed']}"
        for name, digest in run["artifacts"].items():
            assert sha256(seed_dir / name) == digest
        _, trace = read_bundle(seed_dir / "bofl_ablation_metrics.csv", seed_dir / "bofl_trace.json")
        rows, clients, fixed = extract_seed(trace)
        assert trace["config"]["seed"] == run["seed"]
        assert trace["source_sha256"] == {name: manifest["source_sha256"][name] for name in trace["source_sha256"]}
        all_rows.extend(rows); all_clients.extend(clients); fixed_ids.add(fixed)
    assert len(fixed_ids) == 1
    recorded = list(csv.DictReader((directory / "per_seed.csv").open()))
    assert len(recorded) == 60
    for expected, actual in zip(all_rows, recorded):
        assert actual["arm"] == expected["arm"]
        assert all(float(actual[key]) == value for key, value in expected.items() if key != "arm")
    assert len(all_clients) == len(list(csv.DictReader((directory / "per_client.csv").open()))) == 480
    assert summarize(all_rows, resamples=manifest["statistics"]["resamples"],
                     bootstrap_seed=manifest["statistics"]["bootstrap_seed"]) == json.loads((directory / "statistics.json").read_text())


def test_declared_matrix_changes_only_seed():
    assert DEFAULT_SEEDS == tuple(range(2027, 2047))
    baseline = asdict(Config())
    for seed in DEFAULT_SEEDS:
        options = asdict(Config(seed=seed))
        assert {key for key in options if options[key] != baseline[key]} == {"seed"}


def test_seed_control_repeats_partitions_and_changes_conditions_without_resplitting():
    first = load_data(Config(seed=2027))
    repeat = load_data(Config(seed=2027))
    other = load_data(Config(seed=2028))
    for index in range(5):
        np.testing.assert_array_equal(first[index], repeat[index])
        np.testing.assert_array_equal(first[index], other[index])  # fixed split/warm-start/features
    for left, right in zip(first[5], repeat[5]):
        np.testing.assert_array_equal(left, right)
    assert first[6]["client_partitions"] != other[6]["client_partitions"]
    assert make_schedule(Config(seed=2027)) == make_schedule(Config(seed=2027))
    assert make_schedule(Config(seed=2027)) != make_schedule(Config(seed=2028))
    for stream in (5, 6, 10, 11):
        np.testing.assert_array_equal(rng_for(2027, stream, 3).normal(size=12),
                                      rng_for(2027, stream, 3).normal(size=12))
        assert not np.array_equal(rng_for(2027, stream, 3).normal(size=12),
                                  rng_for(2028, stream, 3).normal(size=12))
    assert not np.array_equal(rng_for(2027, 10, 3).normal(size=12), rng_for(2027, 11, 3).normal(size=12))


def test_exact_admission_denominators_and_no_silent_client_exclusion(recorded_trace):
    rows, clients, fixed = extract_seed(recorded_trace)
    assert len(rows) == 3 and len(clients) == 24 and len(fixed) == 64
    for row in rows:
        assert row["updates_scheduled"] == row["updates_arrived"] == 96
        assert row["malicious_updates_submitted"] == 26 and row["honest_updates_submitted"] == 70
        assert row["failed_clients"] == row["excluded_clients"] == row["missing_updates"] == 0
        assert row["total_acceptance_rate"] == pytest.approx(1-row["total_updates_rejected"]/96)
    assert rows[2]["malicious_updates_rejected"] == 20 and rows[2]["honest_updates_rejected"] == 45
    assert rows[2]["honest_acceptance_rate"] == pytest.approx(25/70)
    assert rows[2]["buffered_updates"] == 96 and rows[2]["completed_buffers"] == 24
    assert [row["completed_aggregations"] for row in rows] == [96, 96, 24]
    assert rows[0]["buffered_updates"] == rows[1]["buffered_updates"] == 0
    for row in rows:
        group = [client for client in clients if client["arm"] == row["arm"]]
        assert sum(client["submitted"] for client in group) == 96
        assert sum(client["rejected"] for client in group) == row["total_updates_rejected"]


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "attack", "rate", "batch", "admitted", "split", "config"])
def test_incomplete_or_unpaired_seed_is_not_reported_as_a_success(recorded_trace, mutation):
    trace = copy.deepcopy(recorded_trace)
    arm = trace["arms"][2]
    if mutation == "missing": arm["events"].pop()
    elif mutation == "duplicate": arm["events"][-1] = copy.deepcopy(arm["events"][0])
    elif mutation == "attack": arm["events"][0]["attack"] = "sign_flip"
    elif mutation == "rate": arm["metrics"]["honest_false_rejection_rate_fpr"] = 0
    elif mutation == "batch": arm["events"][0]["sample_indices_sha256"] = "different"
    elif mutation == "admitted": arm["rounds"][0]["admitted"] += 1
    elif mutation == "split": trace["dataset"]["test_indices"][0] = trace["dataset"]["train_indices"][0]
    else: trace["config"]["attack_scale"] = 9
    with pytest.raises(ValueError):
        extract_seed(trace)


def arithmetic_rows():
    # Simple matched numerical fixtures to test the estimator, never model metrics.
    return [{"arm": arm, "seed": seed, "arithmetic_fixture": float(seed + offset)}
            for seed in (1, 2, 3) for arm, offset in zip(ARMS, (0, 2, 3))]


def test_statistics_resample_seeds_and_use_paired_differences():
    rows = arithmetic_rows()
    result = summarize(rows, resamples=10000, bootstrap_seed=5)
    assert result == summarize(list(reversed(rows)), resamples=10000, bootstrap_seed=5)
    assert result["completed_seeds"] == [1, 2, 3]
    for row, mean in zip(result["arm_statistics"], (2, 4, 5)):
        assert row["n_seeds"] == 3 and row["mean"] == mean and row["std"] == 1
        assert row["ci95_low"] <= mean <= row["ci95_high"]
    for row, difference in zip(result["paired_comparisons"], (3, 1, 2)):
        assert row["n_seeds"] == 3 and row["mean"] == difference
        assert row["std"] == 0 and row["ci95_low"] == row["ci95_high"] == difference
        assert row["positive_differences"] == 3
    # Update/client counts do not enlarge the number of experimental replicates.
    assert all(row["n_seeds"] == 3 for row in result["paired_comparisons"])


def test_invalid_statistics_do_not_drop_unpaired_or_nonfinite_rows():
    rows = arithmetic_rows()
    with pytest.raises(ValueError): summarize(rows[:-1], resamples=1000)
    with pytest.raises(ValueError): summarize(rows + [rows[0]], resamples=1000)
    rows[0]["arithmetic_fixture"] = float("nan")
    with pytest.raises(ValueError): summarize(rows, resamples=1000)
    singleton = summarize(arithmetic_rows()[:3], resamples=1000)
    assert all(row["std"] is None and row["ci95_low"] is None for row in singleton["arm_statistics"])


def test_failed_seed_is_retained_stops_matrix_and_is_not_replaced(tmp_path, monkeypatch):
    import experiments.bofl_multiseed as module
    real_run = subprocess.run

    def fail_benchmark(arguments, **kwargs):
        if "experiments.bofl_benchmark" in arguments:
            return subprocess.CompletedProcess(arguments, 7, "", "Injected execution fault; not experiment data")
        return real_run(arguments, **kwargs)

    monkeypatch.setattr(module.subprocess, "run", fail_benchmark)
    output = tmp_path / "matrix"
    manifest = run_matrix(output, [7, 8], resamples=1000)
    assert manifest["status"] == "incomplete"
    assert manifest["seeds_completed"] == [] and manifest["seeds_failed"] == [7]
    assert [record["status"] for record in manifest["runs"]] == ["failed", "not_run"]
    assert manifest["runs"][0]["returncode"] == 7
    assert "Injected execution fault" in (output / "seed_7/stderr.txt").read_text()
    assert not (output / "seed_8").exists()
    assert not (output / "per_seed.csv").exists()
    assert json.loads((output / "statistics.json").read_text())["completed_seeds"] == []
    before = (output / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError): run_matrix(output, [7, 8], resamples=1000)
    assert (output / "manifest.json").read_bytes() == before


@pytest.mark.parametrize("seeds", [[7], [7, 7], [-1, 7], [True, 7]])
def test_matrix_rejects_invalid_seed_declarations(tmp_path, seeds):
    with pytest.raises(ValueError): run_matrix(tmp_path / "matrix", seeds)
    assert not (tmp_path / "matrix").exists()


@pytest.mark.parametrize("path", ["server/audit", "android/audit", "docs/audit", ".git/audit"])
def test_matrix_cannot_write_into_models_source_or_git_history(path):
    with pytest.raises(ValueError): run_matrix(ROOT / path, [7, 8])
