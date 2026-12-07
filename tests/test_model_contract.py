import base64
import json
import struct
import zlib

import numpy as np
import pytest

from dependability import candidate_decision, usable_evaluation, verify_integrity
from fl_math import clipped_fedavg, l2_norm
from model_eval import LABELS, evaluate, multiclass_report, probabilities
from model_manager import LAYER_SCHEMA, ModelManager
from conftest import ROOT


def encoded_raw(raw):
    return base64.b64encode(zlib.compress(raw)).decode()


def test_real_shipped_cache_reproduces_committed_baseline(manager):
    with np.load(ROOT / "server/models/validation_features.npz", allow_pickle=False) as cache:
        measured = evaluate(cache["features"], cache["labels"], manager.global_weights)
    baseline = json.loads((ROOT / "server/models/baseline_metrics.json").read_text())
    for key in ("accuracy", "macro_f1", "loss"):
        assert measured[key] == pytest.approx(baseline[key], abs=1e-6)
    assert measured["num_samples"] == 4952


def test_four_tensor_round_trip_and_true_wire_size(manager):
    payload = manager.get_serialized_weights()
    raw = zlib.decompress(base64.b64decode(payload))
    assert len(raw) == 1056812
    for actual, expected in zip(manager.deserialize_weights(payload), manager.global_weights):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("mutation", ["truncated", "trailing_raw", "trailing_zlib", "shape", "nan", "bomb", "invalid_base64"])
def test_decoder_rejects_malformed_and_oversized_streams(manager, mutation):
    valid = manager.get_serialized_weights()
    raw = zlib.decompress(base64.b64decode(valid))
    if mutation == "truncated": payload = encoded_raw(raw[:-1])
    elif mutation == "trailing_raw": payload = encoded_raw(raw + b"x")
    elif mutation == "trailing_zlib": payload = base64.b64encode(base64.b64decode(valid) + zlib.compress(b"x")).decode()
    elif mutation == "shape": payload = encoded_raw(struct.pack("<I", 4) + raw[4:])
    elif mutation == "nan": payload = encoded_raw(raw[:4] + struct.pack("<f", float("nan")) + raw[8:])
    elif mutation == "bomb": payload = encoded_raw(bytes(1056812 * 4))
    else: payload = "not!base64"
    with pytest.raises(ValueError): manager.deserialize_weights(payload)


def test_frozen_tensor_enforcement_and_finite_norm(manager):
    update = [w.copy() for w in manager.global_weights]
    assert verify_integrity(update, manager.global_weights)[1] == "zero_delta"
    update[3][0] += 0.01
    assert verify_integrity(update, manager.global_weights)[0]
    update[0].flat[0] += 1
    assert verify_integrity(update, manager.global_weights)[1] == "frozen_layer_modified"


def test_fedavg_clips_joint_delta_not_individual_tensors(manager):
    base = manager.global_weights
    update = [w.copy() for w in base]
    update[2] += 0.5
    update[3] += 0.5
    result = clipped_fedavg(base, [update], [8], 0.1)
    for i in (0, 1): np.testing.assert_array_equal(result[i], base[i])
    assert l2_norm([w - g for w, g in zip(result, base)]) <= 0.10001


@pytest.mark.parametrize("scalars", [[0], [-1], [float("nan")], [float("inf")]])
def test_aggregation_rejects_invalid_influence_weights(manager, scalars):
    with pytest.raises(ValueError): clipped_fedavg(manager.global_weights, [manager.global_weights], scalars, 1)


def test_atomic_npz_is_authoritative_over_legacy_version_mirror(manager, model_dir):
    new = [w.copy() for w in manager.global_weights]
    new[3][0] += 0.01
    version = manager.current_version + 1
    manager.update_global_weights(new)
    (model_dir / "model_version.txt").write_text("999999")
    restored = ModelManager(str(model_dir))
    assert restored.current_version == version
    for actual, expected in zip(restored.global_weights, new): np.testing.assert_array_equal(actual, expected)


def test_atomic_commit_failure_keeps_memory_and_disk(manager, model_dir, monkeypatch):
    import model_manager
    before = (model_dir / "head_weights.npz").read_bytes()
    version = manager.current_version
    old = [w.copy() for w in manager.global_weights]
    update = [w.copy() for w in old]
    update[3][0] += 0.01
    def fail_replace(*_): raise OSError("injected disk failure (invariant test, not an accuracy experiment)")
    monkeypatch.setattr(model_manager.os, "replace", fail_replace)
    with pytest.raises(OSError): manager.update_global_weights(update)
    assert (model_dir / "head_weights.npz").read_bytes() == before
    assert manager.current_version == version
    for actual, expected in zip(manager.global_weights, old): np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("report", [{}, {"available": False}, {"available": True, "accuracy": float("nan"), "macro_f1": .5, "loss": 1}])
def test_validation_unavailable_fails_closed(report):
    assert not usable_evaluation(report)
    assert candidate_decision(report, report, human_labels=True, baseline_f1=.3) == "validation_unavailable"


def test_legacy_validation_guard_anchor_does_not_move_per_round():
    # Policy boundary values only, not measured learning/accuracy results.
    before = {"available": True, "accuracy": .3, "macro_f1": .295, "loss": 2}
    after = before | {"macro_f1": .285}
    assert candidate_decision(before, after, human_labels=True, baseline_f1=.305) == "validation_regression"
    assert candidate_decision(before, before, human_labels=False, baseline_f1=.305) == "validation_regression"


@pytest.mark.parametrize("invalid", [np.zeros((0, 1024)), np.full((1, 1024), np.nan), np.zeros((1, 5))])
def test_evaluator_refuses_invalid_features(manager, invalid):
    with pytest.raises(ValueError): probabilities(invalid, manager.global_weights)


def test_evaluator_refuses_invalid_labels():
    with pytest.raises(ValueError): multiclass_report(np.array([7]), np.full((1, 7), 1/7))


@pytest.mark.parametrize("mismatch", ["backbone", "profile", "labels", "non_finite", "baseline_hash", "baseline_nan"])
def test_mismatched_validation_artifacts_fail_closed(manager, model_dir, tmp_path, mismatch):
    from config import ServerConfig
    from fl_coordinator import FLCoordinator
    from metrics import MetricsStore
    cache_path=model_dir / "validation_features.npz"
    with np.load(cache_path,allow_pickle=False) as cache:
        data={key:cache[key].copy() for key in cache.files}
    if mismatch == "backbone": data["backbone_sha256"]=np.asarray("not-the-deployed-backbone")
    elif mismatch == "profile": data["input_preprocessing"]=np.asarray("embedded_raw_rgb_v2")
    elif mismatch == "labels": data["label_names"]=data["label_names"][::-1]
    elif mismatch == "non_finite": data["features"][0,0]=np.nan
    else:
        path=model_dir / "baseline_metrics.json"; baseline=json.loads(path.read_text())
        if mismatch == "baseline_nan": baseline["macro_f1"] = float("nan")
        else: baseline["backbone_sha256"] = "different"
        path.write_text(json.dumps(baseline))
    np.savez_compressed(cache_path,**data)
    coordinator=FLCoordinator(ServerConfig(),MetricsStore(str(tmp_path/"history.json")),manager)
    report=coordinator._run_evaluation(persist=False)
    assert report["available"] is False
    assert coordinator._run_evaluation(persist=False)["available"] is False
    assert manager.current_version == 2


def test_packaged_readme_rewrites_all_source_only_links_source_guard():
    # Source guard only; no Windows/PowerShell/package execution is claimed.
    import re
    workflow = (ROOT / ".github/workflows/build-windows-aggregator.yml").read_text()
    readme = (ROOT / "README.md").read_text()
    source_roots = {target.split("/")[0] for target in re.findall(r'\]\(([^)]+)\)', readme)
                    if target.startswith(("android/", "server/", "experiments/", "tests/", "results/"))}
    assert source_roots == {"android", "server", "experiments", "tests", "results"}
    for folder in source_roots:
        assert f'$projectReadme.Replace("]({folder}/", "]($sourceUrl/{folder}/")' in workflow
    assert 'blob/$env:GITHUB_SHA' in workflow


def test_android_identity_checks_are_fail_closed_source_guard():
    # Source guard, not an Android compiler, HTTP-client or device execution.
    network = ROOT / "android/app/src/main/java/com/fgt/galleryfl/data/network"
    sync = (network / "GallerySyncEngine.kt").read_text()
    websocket = (network / "FGTWebSocketClient.kt").read_text()
    requests = (network / "FGTApiService.kt").read_text()
    reconciler = (network / "ModelReconciler.kt").read_text()
    activity = (ROOT / "android/app/src/main/java/com/fgt/galleryfl/MainActivity.kt").read_text()
    # Wiring guards supplement execution of the production reconciliation/router
    # in SyncChecks.kt; they are not Android networking/device tests.
    assert "ModelReconciler.checkedDownloadVersion(" in sync
    for header in ("X-Model-Format", "X-Model-Version", "X-Model-Backbone-SHA256", "X-Model-Input-Profile"):
        assert f'response.headers()["{header}"]' in sync
    assert 'require(format == "full")' in reconciler
    assert 'require(backbone != null && backbone == expectedBackbone)' in reconciler
    assert 'require(profile != null && profile == expectedProfile)' in reconciler
    assert 'takeIf { it > 0 } ?: error("Missing or invalid model version")' in reconciler
    assert 'takeUnless { it == "legacy" }' not in sync
    assert 'sessionId: String = "legacy"' not in websocket
    assert 'data.optString("session_id", "").takeIf { it.isNotBlank() } ?: return' in websocket
    assert 'events.updateRequested(sessionId)\n                        onUpdateRequested?.invoke' in websocket
    assert 'events.connected()' in websocket
    assert '"round_completed" -> events.completed' in websocket
    assert '"training_complete" -> events.completed' in websocket
    assert 'sessionId == activeSessionId' in reconciler
    assert 'if (trainingRequest?.first == sessionId)' in activity
    assert 'trainingJob?.cancel() // Never a connection or read-only refresh job.' in activity
    assert 'wsClient.onModelRefreshRequested' in activity
    assert 'requestedUrl == serverUrl && result.model.version >= (model?.version ?: 0)' in activity
    assert 'requestedUrl == serverUrl && latest.version >= (model?.version ?: 0)' in activity
    assert 'require(config.sessionId.isNotBlank())' in sync
    assert 'requireCurrentServer(url)' in sync
    assert 'if (switchingServer) null else ModelStateStore.load(appContext)' in sync
    assert requests.count('val session_id: String,') == 2
    assert 'session_id: String?' not in requests


def test_windows_launcher_reads_atomic_version_without_executing_windows(manager, model_dir):
    from windows_entry import _read_version
    update=[w.copy() for w in manager.global_weights]; update[3][0]+=.01
    manager.update_global_weights(update)
    (model_dir / "model_version.txt").write_text("1")
    assert _read_version(model_dir / "model_version.txt") == manager.current_version
