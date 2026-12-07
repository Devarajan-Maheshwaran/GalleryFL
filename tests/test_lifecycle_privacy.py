import asyncio
import json
import threading

import numpy as np
import pytest

from config import ServerConfig
from fl_coordinator import FLCoordinator
from metrics import MetricsStore
from experiments.privacy_reference import composed_epsilon, gaussian_sigma
from security import RateLimiter
from ws_manager import ws_manager


@pytest.mark.parametrize("epsilon", [.1, 1, 3, 10])
@pytest.mark.parametrize("steps", [1,3,10])
def test_replace_one_gaussian_zcdp_composition(epsilon, steps):
    sigma = gaussian_sigma(epsilon, 1e-5, 1, 100, steps)
    assert composed_epsilon(sigma, 1, 100, steps, 1e-5) == pytest.approx(epsilon, rel=1e-12)
    assert gaussian_sigma(epsilon, 1e-5, 2, 100, steps) == pytest.approx(2*sigma)


@pytest.mark.parametrize("args", [(0,1e-5,1,10,1),(3,0,1,10,1),(3,1e-5,0,10,1),(3,1e-5,1,0,1),(3,1e-5,1,10,0),(float("nan"),1e-5,1,10,1),(float("inf"),1e-5,1,10,1)])
def test_invalid_noise_config_is_not_silently_zero_noise(args):
    with pytest.raises(ValueError): gaussian_sigma(*args)


def test_historical_overloaded_score_is_not_relabelled_as_measured_accuracy(tmp_path):
    path=tmp_path / "history.json"
    path.write_text(json.dumps({"history":[{"round":1,"timestamp":1,"num_clients":2,"global_accuracy":.9,"global_loss":.1}]}))
    metrics=MetricsStore(str(path))
    row=metrics.history[0]
    assert row.global_accuracy is None and row.global_macro_f1 is None and row.global_loss is None
    assert row.historical_reported == {"score":.9,"loss":.1}
    metrics.save()
    assert MetricsStore(str(path)).history[0].historical_reported == row.historical_reported


def test_rejected_release_budgets_are_not_refunded(tmp_path):
    metrics=MetricsStore(str(tmp_path / "history.json"))
    metrics.observe_release("a","name",3,1e-5)
    metrics.record_rejection("stale_version")
    metrics.observe_release("a","name",3,1e-5)
    c=metrics.client_cumulative["a"]
    assert c.cumulative_epsilon == 6 and c.cumulative_delta == 2e-5 and c.releases_observed == 2
    assert c.rounds_participated == 0


def test_rate_limit_is_session_scoped_without_sleeping():
    limiter=RateLimiter()
    assert limiter.check("a",1,"session-1")
    assert not limiter.check("a",1,"session-1")
    assert limiter.check("a",1,"session-2")


@pytest.mark.parametrize("session", [None, ""])
@pytest.mark.parametrize("method", ["submit_client_update", "skip_client_update"])
def test_coordinator_rejects_missing_session_even_without_api_validation(manager, tmp_path, session, method):
    coordinator = FLCoordinator(ServerConfig(), MetricsStore(str(tmp_path / "history.json")), manager)
    coordinator.is_training = True
    coordinator.session_id = "current-session"
    coordinator.current_round = 1
    coordinator._round_key = (coordinator.session_id, 1, manager.current_version)
    coordinator.round_participants = {"a", "b"}
    metadata = {"round": 1, "base_model_version": manager.current_version, "session_id": session}
    if method == "submit_client_update":
        accepted = coordinator.submit_client_update("a", manager.global_weights, metadata)
    else:
        accepted = coordinator.skip_client_update("a", metadata)
    assert not accepted and coordinator.last_rejection_reason == "missing_session"
    assert not coordinator.client_updates and not coordinator.skipped_clients


async def test_stale_timeout_cannot_close_a_new_session(manager, tmp_path):
    store=MetricsStore(str(tmp_path / "history.json"))
    coordinator=FLCoordinator(ServerConfig(max_rounds=1),store,manager)
    online=ws_manager.online_clients.copy()
    try:
        ws_manager.online_clients.update({"a","b"})
        for cid in ("a","b"): coordinator.register_client(cid,{})
        assert await coordinator.start_training()
        old=coordinator._round_key
        coordinator.stop()
        assert await coordinator.start_training()
        assert coordinator._round_key != old
        await coordinator._aggregate_and_advance(old)
        assert coordinator.is_training and not store.history
    finally:
        coordinator.stop()
        ws_manager.online_clients.clear(); ws_manager.online_clients.update(online)


async def test_stop_wins_over_awaited_real_evaluation(manager, tmp_path):
    store=MetricsStore(str(tmp_path / "history.json"))
    coordinator=FLCoordinator(ServerConfig(max_rounds=1),store,manager)
    online=ws_manager.online_clients.copy()
    started, finish=threading.Event(),threading.Event()
    try:
        ws_manager.online_clients.update({"a","b"})
        for cid in ("a","b"): coordinator.register_client(cid,{})
        assert await coordinator.start_training()
        old=[w.copy() for w in manager.global_weights]
        version=manager.current_version
        for cid in ("a","b"):
            update=[w.copy() for w in old]; update[3][0]+=.01
            coordinator.client_updates[cid]=update
            coordinator.client_metadata[cid]={"num_samples":8,"human_labeled_samples":8,"pseudo_labeled_samples":0,"delta_norm":.01}
        evaluate=coordinator._evaluate_pair
        def delayed(current,candidate):
            started.set()
            if not finish.wait(5): raise TimeoutError("Test synchronization timed out")
            return evaluate(current,candidate)  # Real cache evaluation, not invented metrics.
        coordinator._evaluate_pair=delayed
        task=asyncio.create_task(coordinator._aggregate_and_advance(coordinator._round_key))
        assert await asyncio.to_thread(started.wait,5)
        coordinator.stop(); finish.set()
        await asyncio.wait_for(task,5)
        assert manager.current_version == version and not store.history
        for actual,expected in zip(manager.global_weights,old): np.testing.assert_array_equal(actual,expected)
    finally:
        finish.set(); coordinator.stop()
        ws_manager.online_clients.clear(); ws_manager.online_clients.update(online)


@pytest.mark.parametrize("max_rounds", [1, 2])
async def test_restart_during_completion_broadcast_cannot_advance_new_session(manager, tmp_path, monkeypatch, max_rounds):
    store = MetricsStore(str(tmp_path / "history.json"))
    coordinator = FLCoordinator(ServerConfig(max_rounds=max_rounds), store, manager)
    online = ws_manager.online_clients.copy()
    replacement = {}

    async def restart_on_completion(message):
        if message["type"] == "round_completed":
            coordinator.stop()
            assert await coordinator.start_training()
            replacement["key"] = coordinator._round_key

    monkeypatch.setattr(ws_manager, "broadcast", restart_on_completion)
    try:
        ws_manager.online_clients.update({"a", "b"})
        for cid in ("a", "b"):
            coordinator.register_client(cid, {})
        assert await coordinator.start_training()
        old_key = coordinator._round_key
        for cid in ("a", "b"):
            update = [w.copy() for w in manager.global_weights]
            update[3][0] += 1e-5
            coordinator.client_updates[cid] = update
            coordinator.client_metadata[cid] = {
                "num_samples": 8, "human_labeled_samples": 8, "pseudo_labeled_samples": 0,
            }
        await coordinator._aggregate_and_advance(old_key)
        assert replacement["key"][0] != old_key[0]
        assert coordinator.is_training
        assert coordinator.current_round == 1
        assert coordinator._round_key == replacement["key"]
        assert len(store.history) == 1 and store.history[0].session_id == old_key[0]
    finally:
        coordinator.stop()
        ws_manager.online_clients.clear()
        ws_manager.online_clients.update(online)


async def test_auxiliary_storage_failure_stops_after_atomic_model_commit(manager, tmp_path, monkeypatch):
    # Real legacy-cache evaluation with a tiny contract perturbation; no gain claim.
    import fl_coordinator
    from model_manager import ModelManager
    store = MetricsStore(str(tmp_path / "history.json"))
    coordinator = FLCoordinator(ServerConfig(max_rounds=2), store, manager)
    online = ws_manager.online_clients.copy()
    try:
        ws_manager.online_clients.update({"a", "b"})
        for cid in ("a", "b"): coordinator.register_client(cid, {})
        assert await coordinator.start_training()
        version = manager.current_version
        for cid in ("a", "b"):
            update = [w.copy() for w in manager.global_weights]; update[3][0] += 1e-5
            coordinator.client_updates[cid] = update
            coordinator.client_metadata[cid] = {"num_samples": 8, "human_labeled_samples": 8, "pseudo_labeled_samples": 0}
        def disk_full(*_): raise OSError("Injected auxiliary storage fault, not an accuracy experiment")
        monkeypatch.setattr(fl_coordinator, "atomic_write_json", disk_full)
        await coordinator._aggregate_and_advance(coordinator._round_key)
        assert not coordinator.is_training and coordinator._round_key is None
        # A committed checkpoint stays authoritative even if later telemetry fails.
        assert manager.current_version == version + 1
        restored = ModelManager(manager.model_dir)
        for actual, expected in zip(restored.global_weights, manager.global_weights):
            np.testing.assert_array_equal(actual, expected)
    finally:
        coordinator.stop()
        ws_manager.online_clients.clear(); ws_manager.online_clients.update(online)
