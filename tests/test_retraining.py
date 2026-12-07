import hashlib
import json

import numpy as np
import pytest

from conftest import ROOT
from experiments.head_pipeline import (BACKBONE_SHA256, LEGACY, RAW_RGB, Backbone, calibrate_thresholds,
                           extract_manifest, fit_head, fold_normalization, forward_with_hidden, loss_gradients,
                           read_manifest, safe_output, selective_report, train_candidate, write_candidate_bundle)
from model_eval import LABELS, probabilities


def real_feature_rows(count=7):
    with np.load(ROOT / "server/models/validation_features.npz", allow_pickle=False) as cache:
        indices = np.concatenate([np.flatnonzero(cache["labels"] == c)[:count] for c in range(7)])
        return cache["features"][indices].copy(), cache["labels"][indices].copy()


def test_normalization_fold_preserves_real_feature_inference():
    x, _ = real_feature_rows(2)
    mean, scale = x.mean(axis=0), x.std(axis=0).clip(1e-3)
    rng = np.random.default_rng(6)  # Head-only unit initialization, never a random backbone.
    weights = [rng.normal(0,.01,(1024,256)).astype(np.float32), np.zeros(256,np.float32),
               rng.normal(0,.01,(256,7)).astype(np.float32), np.zeros(7,np.float32)]
    expected = forward_with_hidden((x - mean) / scale, weights)[1]
    np.testing.assert_allclose(probabilities(x, fold_normalization(weights, mean, scale)), expected, atol=2e-6)


def test_categorical_gradients_match_finite_differences_on_real_features():
    x, y = real_feature_rows(1)
    x = ((x - x.mean(axis=0)) / x.std(axis=0).clip(1e-3))[:, :8]
    rng = np.random.default_rng(3)
    weights = [rng.normal(0,.1,(8,4)), np.ones(4)*.2, rng.normal(0,.1,(4,7)), np.zeros(7)]
    loss, gradients = loss_gradients(x, y, weights)
    for layer, index in ((0,(2,1)), (1,(1,)), (2,(2,3)), (3,(4,))):
        old = weights[layer][index]
        step = 1e-5
        weights[layer][index] = old + step
        plus = loss_gradients(x,y,weights)[0]
        weights[layer][index] = old - step
        minus = loss_gradients(x,y,weights)[0]
        weights[layer][index] = old
        assert gradients[layer][index] == pytest.approx((plus-minus)/(2*step), abs=1e-7)


def test_cpu_head_fit_is_reproducible_and_four_tensor_compatible():
    # Execution of retraining math, not an independent accuracy experiment.
    x,y = real_feature_rows(4)
    train = np.arange(len(y)) % 2 == 0
    a, log_a = fit_head(x[train], y[train], x[~train], y[~train], epochs=3, seed=12)
    b, log_b = fit_head(x[train], y[train], x[~train], y[~train], epochs=3, seed=12)
    for first, second in zip(a,b): np.testing.assert_array_equal(first, second)
    assert [w.shape for w in a] == [(1024,256),(256,),(256,7),(7,)]
    assert log_a == log_b and len(log_a) == 3
    assert np.isfinite(probabilities(x,a)).all()


def test_legacy_cache_cannot_masquerade_as_provenance_aware_retraining(tmp_path):
    with pytest.raises(ValueError, match="provenance"):
        train_candidate(ROOT / "server/models/validation_features.npz", tmp_path / "candidate", epochs=1, lr=.003, seed=0)


def test_empty_evidence_disables_automatic_class_assignment():
    # Boundary test of the threshold policy, not a claimed precision result.
    y = np.arange(7)
    probs = np.eye(7, dtype=np.float32)
    gates = calibrate_thresholds(y, probs)
    assert np.all(gates > 1)
    report = selective_report(y, probs, gates)
    assert report["coverage"] == 0 and report["selective_accuracy"] is None


@pytest.mark.parametrize("directory", ["server/models", "android", "android/app/src/main/assets"])
def test_tools_refuse_to_overwrite_shipped_artifacts(directory):
    with pytest.raises(ValueError): safe_output(ROOT / directory / "candidate.npz")


def test_manifest_rejects_duplicate_bytes_and_group_leakage(tmp_path):
    # Manifest-validation-only byte fixtures. No inference/accuracy on these.
    rows=[]
    for i, split in enumerate(("train", "test")):
        path=tmp_path / f"asset{i}.bin"
        path.write_bytes(bytes([i]))
        rows.append({"path":path.name, "label":"people", "split":split, "group":"same-person",
                     "source":"validation unit fixture", "license":"not an image dataset", "sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest=tmp_path / "manifest.json"
    manifest.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="group"): read_manifest(manifest)
    rows[1]["group"]="different-person"
    rows[1]["path"]=rows[0]["path"]
    rows[1]["sha256"]=rows[0]["sha256"]
    manifest.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Duplicate"): read_manifest(manifest)


def test_exact_shipped_backbone_on_pinned_public_images_if_downloaded():
    image = ROOT / ".cache/smoke-images/astronaut.png"
    if not image.exists(): pytest.skip("Run python -m scripts.smoke_backbone --download --output results/backbone_smoke.json for public real-image integration checks")
    pytest.importorskip("ai_edge_litert")
    fixture = json.loads((ROOT / "tests/fixtures/smoke_images.json").read_text())["images"][0]
    assert hashlib.sha256(image.read_bytes()).hexdigest() == fixture["sha256"]
    backbone=Backbone()
    legacy = backbone.extract(image, LEGACY)
    raw = backbone.extract(image, RAW_RGB)
    assert legacy.shape == raw.shape == (1024,)
    assert np.isfinite(legacy).all() and np.isfinite(raw).all()
    np.testing.assert_array_equal(legacy, backbone.extract(image, LEGACY))
    assert not np.array_equal(legacy,raw)


@pytest.mark.parametrize("profile", [LEGACY, RAW_RGB])
def test_real_image_manifest_extracts_provenance_and_refuses_missing_class_training(tmp_path, profile):
    directory=ROOT / ".cache/smoke-images"
    if not (directory / "astronaut.png").exists(): pytest.skip("Download pinned public-image fixtures first")
    pytest.importorskip("ai_edge_litert")
    rows=[]
    for filename,label,split in (("astronaut.png","people","train"),("chelsea.png","nature","val")):
        image=directory / filename
        rows.append({"path":str(image),"label":label,"split":split,"group":filename,
                     "source":"scikit-image pinned public fixtures; two-image extraction test only", "license":"public domain/CC0 per tests/fixtures/smoke_images.json",
                     "sha256":hashlib.sha256(image.read_bytes()).hexdigest()})
    manifest=tmp_path / "manifest.json"; manifest.write_text(json.dumps(rows))
    output=tmp_path / "features.npz"
    extract_manifest(manifest, output, profile)
    with np.load(output,allow_pickle=False) as cache:
        assert cache["features"].shape == (2,1024)
        assert cache["input_preprocessing"].item() == profile
        assert cache["backbone_sha256"].item() == BACKBONE_SHA256
    assert output.with_suffix(".provenance.json").exists()
    with pytest.raises(ValueError,match="coverage"):
        train_candidate(output,tmp_path / "candidate",epochs=1,lr=.003,seed=0)


def test_candidate_guard_bundle_uses_only_supplied_real_validation_rows(manager, tmp_path):
    # Bundle/loader contract only: real legacy-cache rows + unchanged head.
    # This does NOT forge a fresh-image training manifest or claim new utility.
    from config import ServerConfig
    from fl_coordinator import FLCoordinator
    from metrics import MetricsStore
    from model_manager import ModelManager
    x, y = real_feature_rows(2)
    output = tmp_path / "candidate"
    expected = write_candidate_bundle(output, manager.global_weights, x, y, LEGACY, np.full(7, 1.01))
    assert hashlib.sha256((output / "base_model.tflite").read_bytes()).hexdigest() == BACKBONE_SHA256
    with np.load(output / "validation_features.npz", allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache["features"], x)
        np.testing.assert_array_equal(cache["labels"], y)
        assert set(cache.files) == {"features", "labels", "label_names", "backbone_sha256", "input_preprocessing"}
    restored = ModelManager(str(output))
    assert restored.current_version == 1 and restored.input_preprocessing == LEGACY
    for actual, original in zip(restored.global_weights, manager.global_weights):
        np.testing.assert_array_equal(actual, original)
    coordinator = FLCoordinator(ServerConfig(), MetricsStore(str(tmp_path / "history.json")), restored)
    evaluation = coordinator._run_evaluation(persist=False)
    assert evaluation["available"] and evaluation["num_samples"] == 14
    assert evaluation["macro_f1"] == expected["macro_f1"]
    assert not (output / "test_features.npz").exists()


def test_pipeline_entry_functions_also_refuse_shipped_output_paths(tmp_path):
    with pytest.raises(ValueError, match="never overwrite"):
        extract_manifest(tmp_path / "nonexistent.json", ROOT / "server/models/new.npz", LEGACY)
    with pytest.raises(ValueError, match="never overwrite"):
        train_candidate(tmp_path / "nonexistent.npz", ROOT / "android/candidate", epochs=1, lr=.003, seed=0)


def test_reporting_module_import_does_not_read_or_rewrite_evidence(monkeypatch):
    import importlib
    from pathlib import Path
    import xml.etree.ElementTree as ET

    def unexpected_io(*args, **kwargs):
        raise AssertionError("Importing a command must not consume or generate verification reports")

    with monkeypatch.context() as patch:
        patch.setattr(ET, "parse", unexpected_io)
        patch.setattr(Path, "read_text", unexpected_io)
        patch.setattr(Path, "write_text", unexpected_io)
        module = importlib.import_module("scripts.summarize_checks")
        importlib.reload(module)
    assert callable(module.summarize) and callable(module.main)


@pytest.mark.parametrize("module", ["experiments.verify_model", "scripts.smoke_backbone"])
def test_verification_cli_records_actual_output_and_flags(tmp_path, module):
    import subprocess
    import sys
    output = tmp_path / "fresh-report.json"
    arguments = ["--output", str(output)]
    if module == "scripts.smoke_backbone":
        directory = ROOT / ".cache/smoke-images"
        if not (directory / "astronaut.png").exists():
            pytest.skip("Pinned public-image fixtures not cached")
        pytest.importorskip("ai_edge_litert")
        arguments += ["--features", str(tmp_path / "smoke.npz"), "--image-dir", str(directory)]
    command = [sys.executable, "-m", module, *arguments]
    subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30, check=True)
    report = json.loads(output.read_text())
    assert report["command"] == command
    assert "--download" not in report["command"]
    assert "results/artifact_evaluation.json" not in report["command"]


def test_summary_cli_uses_explicit_reports_without_overwriting_historical_evidence(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    import xml.etree.ElementTree as ET

    # Reuse saved report fixtures to test output routing/provenance only, not
    # to pretend that another engineering verification happened inside this test.
    historical = ROOT / "results"
    reports = tmp_path / "checks"
    reports.mkdir()
    names = ("tests.xml", "kotlin_core.json", "backbone_smoke.json", "artifact_evaluation.json")
    protected = [historical / name for name in (*names, "verification.json", "checks.svg",
                                               "bofl_ablation_metrics.csv", "bofl_trace.json")]
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}
    for name in names:
        shutil.copyfile(historical / name, reports / name)
    command = [sys.executable, "-m", "scripts.summarize_checks", "--results-dir", str(reports),
               "--bofl-results-dir", str(historical)]
    subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=20, check=True)
    report = json.loads((reports / "verification.json").read_text())
    assert report["command"] == command and report["passed"]
    suites = ET.parse(reports / "tests.xml").getroot().iter("testsuite")
    assert report["python_tests"]["tests"] == sum(int(s.get("tests", 0)) for s in suites)
    assert (reports / "checks.svg").is_file()
    for name in ("bofl_ablation_metrics.csv", "bofl_trace.json"):
        relative = os.path.relpath(historical / name, reports)
        assert relative in report["evidence"]
        assert report["evidence_sha256"][relative] == before[historical / name]
        assert not (reports / name).exists()
    missing_reference = [*command[:-1], str(tmp_path / "missing-reference")]
    assert subprocess.run(missing_reference, cwd=ROOT, capture_output=True, timeout=20).returncode != 0
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in before.items())


@pytest.mark.parametrize("module", [
    "experiments.head_pipeline", "experiments.verify_model", "scripts.check_kotlin_core",
    "scripts.check_running_server", "scripts.smoke_backbone", "scripts.summarize_checks", "experiments.bofl_multiseed",
])
def test_reorganized_module_cli_help_is_read_only(module):
    import subprocess
    import sys

    # CLI wiring only: --help must not start research, consume logs or run a server.
    result = subprocess.run([sys.executable, "-m", module, "--help"], cwd=ROOT,
                            capture_output=True, text=True, timeout=20, check=True)
    assert "usage:" in result.stdout
