import base64
import zlib

import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

TOKEN = {"X-FGT-Token": "TEST2345"}


def register(client, cid):
    response = client.post("/api/register", headers=TOKEN, json={"client_id": cid, "nickname": "test", "device_model": "CPU protocol test"})
    assert response.status_code == 200


def receive_type(ws, kind):
    for _ in range(30):
        message = ws.receive_json()
        if message["type"] == kind: return message["data"]
    raise AssertionError(f"No {kind} event in bounded event sequence")


def payload(module, cid, weights):
    manager = module.model_manager
    original = manager.global_weights
    try:
        manager.global_weights = weights
        encoded = manager.get_serialized_weights()
    finally:
        manager.global_weights = original
    return {"client_id": cid, "weights": encoded, "num_samples": 8, "human_labeled_samples": 8,
            "pseudo_labeled_samples": 0, "local_loss": 1.0, "local_accuracy": 0.5,
            "round": module.coordinator.current_round, "base_model_version": manager.current_version,
            "session_id": module.coordinator.session_id or "inactive-test-session"}


def test_public_status_does_not_disclose_access_code_or_nicknames(api_client):
    client, module = api_client
    register(client, "phone-a")
    status = client.get("/api/training/status").json()
    assert status["access_code"] is None and status["online_clients"] == []
    assert "TEST2345" not in str(status) and "access_token" not in status
    for path in ("/api/metrics/history", "/api/metrics/summary", "/api/export/report", "/api/taxonomy/demand"):
        assert client.get(path).status_code == 401
    for path in ("/api/training/start", "/api/training/stop", "/api/training/regenerate-token"):
        assert client.post(path).status_code == 401


def test_dashboard_cookie_and_same_origin_controls(api_client):
    client, module = api_client
    root = client.get("/", follow_redirects=False)
    assert root.status_code == 307 and root.headers["location"] == "/dashboard/"
    assert client.get("/").status_code == 200
    assert client.post("/api/dashboard/session", json={"token": "wrong"}).status_code == 401
    assert client.post("/api/dashboard/session", json={"token": "non-ascii-\u00e9"}).status_code == 401
    assert client.post("/api/dashboard/session", headers={"Origin": "https://not-the-server.invalid"}, json={"token": "TEST2345"}).status_code == 403
    response = client.post("/api/dashboard/session", json={"token": "TEST2345"})
    assert response.status_code == 200 and "httponly" in response.headers["set-cookie"].lower()
    assert client.get("/api/metrics/history").status_code == 200
    assert client.post("/api/training/stop", headers={"Origin": "https://not-the-server.invalid"}).status_code == 403
    with client.websocket_connect("/ws/feed?client_id=dashboard") as ws:
        assert "dashboard" in module.ws_manager.online_clients


def test_dashboard_websocket_requires_authentication(api_client):
    client, _ = api_client
    with pytest.raises(WebSocketDisconnect) as error:
        with client.websocket_connect("/ws/feed?client_id=dashboard"):
            pass
    assert error.value.code == 1008


def test_model_contract_stays_additive_and_profile_mismatch_refused(api_client):
    client, module = api_client
    schema = client.get("/api/model/schema").json()
    assert [entry["shape"] for entry in schema["layers"]] == [[1024,256], [256], [256,7], [7]]
    response = client.get("/api/model/current")
    assert response.headers["x-model-format"] == "full"
    assert response.headers["x-model-input-profile"] == "legacy_double_normalization_v1"
    module.model_manager.deserialize_weights(response.text)
    assert client.post("/api/register", headers=TOKEN, json={"device_model": "test", "nickname": "test", "input_preprocessing": "embedded_raw_rgb_v2"}).status_code == 426
    assert client.post("/api/training/start", headers=TOKEN).status_code == 409
    assert client.post("/api/training/start", headers=TOKEN, json={"min_clients": -1}).status_code == 422


def test_rejected_payload_is_budgeted_and_bounded(api_client):
    client, module = api_client
    for cid in ("phone-a", "phone-b"):
        register(client, cid)
    with client.websocket_connect("/ws/feed?client_id=phone-a", headers=TOKEN) as a, \
            client.websocket_connect("/ws/feed?client_id=phone-b", headers=TOKEN) as b:
        client.post("/api/training/start", headers=TOKEN).raise_for_status()
        receive_type(a, "update_requested"); receive_type(b, "update_requested")
        body = payload(module, "phone-a", module.model_manager.global_weights)
        body["weights"] = base64.b64encode(zlib.compress(bytes(1056812 * 4))).decode()
        assert client.post("/api/training/submit-update", headers=TOKEN, json=body).status_code == 400
        ledger = module.metrics_store.client_cumulative["phone-a"]
        assert ledger.releases_observed == 1 and ledger.cumulative_epsilon == module.config.dp_epsilon
        assert module.metrics_store.rejections["decode_error"] == 1


def test_frozen_layers_stale_round_and_fail_closed_validation_over_real_api(api_client):
    client, module = api_client
    for cid in ("phone-a", "phone-b", "late-phone"): register(client, cid)
    with client.websocket_connect("/ws/feed?client_id=phone-a", headers=TOKEN) as a, \
            client.websocket_connect("/ws/feed?client_id=phone-b", headers=TOKEN) as b:
        assert client.post("/api/training/start", headers=TOKEN).json()["status"] == "started"
        receive_type(a, "update_requested")
        receive_type(b, "update_requested")
        version = module.model_manager.current_version
        old = [w.copy() for w in module.model_manager.global_weights]
        bad = [w.copy() for w in old]
        bad[0].flat[0] += 1
        bad[3][0] += .01
        response = client.post("/api/training/submit-update", headers=TOKEN, json=payload(module, "late-phone", bad))
        assert response.status_code == 409 and response.json()["detail"] == "not_a_participant"
        assert module.trust_scorer.get_score("late-phone") == 1
        response = client.post("/api/training/submit-update", headers=TOKEN, json=payload(module, "phone-a", bad))
        assert response.status_code == 400 and response.json()["detail"] == "frozen_layer_modified"
        # Admission failed without storing an update. Avoid a wall-clock sleep:
        # this resets the anti-flood guard for a separate corrected test request.
        module.rate_limiter.last_update.clear()
        module.coordinator._validation_data = None
        cache = __import__('pathlib').Path(module.model_manager.model_dir) / "validation_features.npz"
        cache.unlink()  # isolated fixture copy: original repository remains intact
        good = [w.copy() for w in old]
        good[3][0] += .01
        assert client.post("/api/training/submit-update", headers=TOKEN, json=payload(module, "phone-a", good)).status_code == 200
        # Disconnecting an admitted client must not erase the observation.
        a.close()
        assert client.post("/api/training/submit-update", headers=TOKEN, json=payload(module, "phone-b", good)).status_code == 200
        completed = receive_type(b, "round_completed")
        assert completed["decision"] == "validation_unavailable" and completed["accepted"] is False
        assert completed["global_accuracy"] is None and completed["global_macro_f1"] is None
        assert completed["num_clients"] == 2
        assert module.model_manager.current_version == version
        for actual, expected in zip(module.model_manager.global_weights, old): np.testing.assert_array_equal(actual, expected)
        assert receive_type(b, "training_complete")["model_version"] == version
        assert module.metrics_store.history[-1].decision == "validation_unavailable"


def test_export_contains_actual_head_not_just_unchanged_backbone(api_client):
    import io, zipfile
    client, module = api_client
    response = client.get("/api/export/bundle", headers=TOKEN)
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        with np.load(io.BytesIO(archive.read("head_weights.npz")), allow_pickle=False) as head:
            for key, expected in zip(("w1", "b1", "w2", "b2"), module.model_manager.global_weights):
                np.testing.assert_array_equal(head[key], expected)
        assert "base_model.tflite" in archive.namelist()


def test_actual_evaluation_commit_event_delta_and_restart(api_client):
    # One tiny contract-fixture perturbation, NOT a claimed FL accuracy gain.
    from model_manager import ModelManager
    client,module=api_client
    for cid in ("a","b"): register(client,cid)
    old=[w.copy() for w in module.model_manager.global_weights]
    version=module.model_manager.current_version
    candidate=[w.copy() for w in old]; candidate[3][0]+=1e-5
    with client.websocket_connect("/ws/feed?client_id=a",headers=TOKEN) as a, \
            client.websocket_connect("/ws/feed?client_id=b",headers=TOKEN) as b:
        assert client.post("/api/training/start",headers=TOKEN).status_code == 200
        request = receive_type(a,"update_requested"); receive_type(b,"update_requested")
        for cid in ("a","b"):
            assert client.post("/api/training/submit-update",headers=TOKEN,json=payload(module,cid,candidate)).status_code == 200
        result=receive_type(a,"round_completed")
        assert result["accepted"] is True and result["decision"] == "committed"
        assert result["validation_available"] is True
        assert result["global_accuracy"] != result["global_macro_f1"]
        assert result["model_version"] == version+1
        assert result["session_id"] == request["session_id"]
        assert receive_type(a,"training_complete").get("session_id") == request["session_id"]
        response=client.get("/api/model/current",params={"client_version":version})
        assert response.headers["x-model-format"] == "delta"
        delta=module.model_manager.deserialize_weights(response.text)
        for base,change,current in zip(old,delta,module.model_manager.global_weights):
            np.testing.assert_allclose(base+change,current,atol=1e-7)
        restored=ModelManager(module.model_manager.model_dir)
        assert restored.current_version == version+1
        for actual,expected in zip(restored.global_weights,module.model_manager.global_weights):
            np.testing.assert_array_equal(actual,expected)


@pytest.mark.parametrize("join_phase", ["final_round", "after_completion"])
def test_observer_reads_final_model_without_becoming_a_participant(api_client, join_phase):
    # Deterministic protocol fixture, not a new BOFL or accuracy experiment.
    from contextlib import ExitStack

    client, module = api_client
    for cid in ("a", "b"):
        register(client, cid)
    initial = module.model_manager.current_version
    candidate = [w.copy() for w in module.model_manager.global_weights]
    candidate[3][0] += 1e-5
    with ExitStack() as sockets:
        a = sockets.enter_context(client.websocket_connect("/ws/feed?client_id=a", headers=TOKEN))
        b = sockets.enter_context(client.websocket_connect("/ws/feed?client_id=b", headers=TOKEN))
        client.post("/api/training/start", headers=TOKEN).raise_for_status()
        request = receive_type(a, "update_requested")
        receive_type(b, "update_requested")
        late = None
        if join_phase == "final_round":
            register(client, "observer")
            late = sockets.enter_context(client.websocket_connect("/ws/feed?client_id=observer", headers=TOKEN))
            assert "observer" not in module.coordinator.round_participants
            assert client.get("/api/model/status").json()["model_version"] == initial
            # Read-only refresh must not confer training/skip admission.
            body = payload(module, "observer", candidate)
            rejected = client.post("/api/training/submit-update", headers=TOKEN, json=body)
            assert rejected.status_code == 409 and rejected.json()["detail"] == "not_a_participant"
            skip = {key: body[key] for key in ("client_id", "round", "base_model_version", "session_id")}
            assert client.post("/api/training/skip-update", headers=TOKEN, json=skip).status_code == 409
        for cid in ("a", "b"):
            client.post("/api/training/submit-update", headers=TOKEN, json=payload(module, cid, candidate)).raise_for_status()
        completion = receive_type(a, "training_complete")
        assert completion["session_id"] == request["session_id"]
        assert completion["model_version"] == initial + 1
        if late is not None:
            received = []
            for _ in range(30):
                event = late.receive_json()
                received.append(event)
                if event["type"] == "training_complete":
                    break
            assert received[-1]["type"] == "training_complete"
            assert not any(event["type"] == "update_requested" for event in received)
        else:
            # No observer socket existed when the original completion was sent.
            register(client, "observer")
            sockets.enter_context(client.websocket_connect("/ws/feed?client_id=observer", headers=TOKEN))
        status = client.get("/api/model/status").json()
        assert status["loaded"] and status["head_present"] and status["model_version"] == initial + 1
        response = client.get("/api/model/current", params={"client_version": 0})
        assert response.status_code == 200 and response.headers["x-model-format"] == "full"
        assert int(response.headers["x-model-version"]) == initial + 1
        assert response.headers["x-model-backbone-sha256"] == module.model_manager.backbone_sha256
        assert response.headers["x-model-input-profile"] == module.model_manager.input_preprocessing
        for actual, expected in zip(module.model_manager.deserialize_weights(response.text), candidate):
            np.testing.assert_allclose(actual, expected, atol=1e-7)
        assert not module.coordinator.is_training and "observer" not in module.coordinator.client_updates


def test_cross_session_update_and_skip_require_current_session(api_client):
    client, module = api_client
    for cid in ("a", "b"): register(client, cid)
    with client.websocket_connect("/ws/feed?client_id=a", headers=TOKEN) as a, \
            client.websocket_connect("/ws/feed?client_id=b", headers=TOKEN) as b:
        assert client.post("/api/training/start", headers=TOKEN).status_code == 200
        first = receive_type(a, "update_requested")
        receive_type(b, "update_requested")
        assert client.post("/api/training/stop", headers=TOKEN).status_code == 200
        for socket in (a, b):
            assert receive_type(socket, "training_complete").get("session_id") == first["session_id"]
        assert client.post("/api/training/start", headers=TOKEN).status_code == 200
        second = receive_type(a, "update_requested")
        receive_type(b, "update_requested")
        assert first["round"] == second["round"] and first["model_version"] == second["model_version"]
        assert first["session_id"] != second["session_id"]
        weights = [w.copy() for w in module.model_manager.global_weights]; weights[3][0] += .01
        old = payload(module, "a", weights) | {"session_id": first["session_id"]}
        response = client.post("/api/training/submit-update", headers=TOKEN, json=old)
        assert response.status_code == 409 and response.json()["detail"] == "stale_session"
        skip = {key: old[key] for key in ("client_id", "round", "base_model_version", "session_id")}
        assert client.post("/api/training/skip-update", headers=TOKEN, json=skip).status_code == 409
        assert not module.coordinator.client_updates and not module.coordinator.skipped_clients
        # The stale response must not consume this new session's anti-flood slot.
        current = payload(module, "a", weights)
        assert client.post("/api/training/submit-update", headers=TOKEN, json=current).status_code == 200
        assert module.metrics_store.client_cumulative["a"].releases_observed == 2
        # Missing identity must not be a compatibility bypass for legacy clients.
        skip.pop("session_id"); skip["client_id"] = "b"
        assert client.post("/api/training/skip-update", headers=TOKEN, json=skip).status_code == 422
        skip["session_id"] = second["session_id"]
        assert client.post("/api/training/skip-update", headers=TOKEN, json=skip).status_code == 200
        assert receive_type(a, "training_complete")["reason"] == "insufficient_usable_updates"


@pytest.mark.parametrize("endpoint", ["submit-update", "skip-update"])
@pytest.mark.parametrize("identity", ["omitted", None, ""])
def test_missing_session_cannot_replay_into_same_round_and_version(api_client, endpoint, identity):
    client, module = api_client
    for cid in ("a", "b"):
        register(client, cid)
    with client.websocket_connect("/ws/feed?client_id=a", headers=TOKEN) as a, \
            client.websocket_connect("/ws/feed?client_id=b", headers=TOKEN) as b:
        client.post("/api/training/start", headers=TOKEN).raise_for_status()
        old = receive_type(a, "update_requested")
        receive_type(b, "update_requested")
        client.post("/api/training/stop", headers=TOKEN).raise_for_status()
        receive_type(a, "training_complete"); receive_type(b, "training_complete")
        client.post("/api/training/start", headers=TOKEN).raise_for_status()
        new = receive_type(a, "update_requested")
        receive_type(b, "update_requested")
        assert (old["round"], old["model_version"]) == (new["round"], new["model_version"])
        assert old["session_id"] != new["session_id"]
        weights = [w.copy() for w in module.model_manager.global_weights]
        weights[3][0] += .01
        body = payload(module, "a", weights)
        if endpoint == "skip-update":
            body = {k: body[k] for k in ("client_id", "round", "base_model_version", "session_id")}
        if identity == "omitted":
            body.pop("session_id")
        else:
            body["session_id"] = identity
        response = client.post(f"/api/training/{endpoint}", headers=TOKEN, json=body)
        assert response.status_code == 422
        assert not module.coordinator.client_updates and not module.coordinator.skipped_clients
        assert module.coordinator.session_id == new["session_id"]
        assert module.coordinator.is_training


@pytest.mark.parametrize("endpoint", ["submit-update", "skip-update"])
def test_round_version_and_duplicate_checks_remain_enforced(api_client, endpoint):
    client, module = api_client
    for cid in ("a", "b"):
        register(client, cid)
    with client.websocket_connect("/ws/feed?client_id=a", headers=TOKEN) as a, \
            client.websocket_connect("/ws/feed?client_id=b", headers=TOKEN) as b:
        client.post("/api/training/start", headers=TOKEN).raise_for_status()
        receive_type(a, "update_requested"); receive_type(b, "update_requested")
        weights = [w.copy() for w in module.model_manager.global_weights]
        weights[3][0] += .01
        body = payload(module, "a", weights)
        if endpoint == "skip-update":
            body = {k: body[k] for k in ("client_id", "round", "base_model_version", "session_id")}
        for field, reason in (("round", "stale_round"), ("base_model_version", "stale_version")):
            bad = body | {field: body[field] - 1}
            response = client.post(f"/api/training/{endpoint}", headers=TOKEN, json=bad)
            assert response.status_code == 409
            assert module.coordinator.last_rejection_reason == reason
            module.rate_limiter.last_update.clear()  # Isolate admission from the anti-flood window.
        response = client.post(f"/api/training/{endpoint}", headers=TOKEN, json=body)
        assert response.status_code == 200
        module.rate_limiter.last_update.clear()
        response = client.post(f"/api/training/{endpoint}", headers=TOKEN, json=body)
        assert response.status_code == 409
        assert module.coordinator.last_rejection_reason == "duplicate_response"
