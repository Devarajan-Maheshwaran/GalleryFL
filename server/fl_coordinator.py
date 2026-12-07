"""Round-scoped coordination over the existing Android REST/WebSocket contract."""
import asyncio
import hashlib
import logging
import time
import uuid
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from config import ServerConfig
from dependability import candidate_decision, usable_evaluation, verify_integrity
from fl_math import clipped_fedavg
from metrics import MetricsStore, RoundMetrics
from model_eval import LABELS, atomic_write_json, evaluate
from model_manager import ModelManager
from runtime import data_path
from ws_manager import ws_manager


class FLCoordinator:
    def __init__(self, config: ServerConfig, metrics_store: MetricsStore, model_manager: ModelManager,
                 trust_scorer=None):
        self.config, self.metrics_store, self.model_manager = config, metrics_store, model_manager
        self.trust_scorer = trust_scorer
        self.current_round = 0
        self.is_training = False
        self.session_start_time = 0.0
        self.session_id = ""
        self.registered_clients = {}
        self.client_updates = {}
        self.client_metadata = {}
        self.skipped_clients = set()
        self.round_participants = set()
        self.round_timeout_seconds = 120
        self._aggregation_lock = asyncio.Lock()
        self._round_key = None
        self._finish_requested = False
        self._timeout_task = None
        self._validation_data = None
        self._baseline_f1 = None
        self.round_rejections = Counter()
        self.last_rejection_reason = ""
        self.last_update_diagnostics = {}

    def register_client(self, client_id, metadata):
        self.registered_clients[client_id] = dict(metadata, last_heartbeat=time.time())
        return True

    def get_online_registered(self):
        return sorted(cid for cid in self.registered_clients if cid in ws_manager.online_clients)

    def record_heartbeat(self, client_id):
        if client_id in self.registered_clients:
            self.registered_clients[client_id]["last_heartbeat"] = time.time()

    async def on_client_reconnected(self, client_id):
        self.record_heartbeat(client_id)
        if (self.is_training and not self._finish_requested and client_id in self.round_participants
                and client_id not in self.client_updates and client_id not in self.skipped_clients):
            await self._request_update(client_id)

    async def start_training(self):
        if self.is_training:
            return False
        if len(self.get_online_registered()) < self.config.min_clients:
            return False
        self.session_id = uuid.uuid4().hex
        self.current_round = 1
        self.session_start_time = time.time()
        self.is_training = True
        await self._run_round()
        return True

    def stop(self):
        self.is_training = False
        self._round_key = None
        task = self._timeout_task
        if task and task is not asyncio.current_task() and not task.done():
            task.cancel()
        self._timeout_task = None

    async def _complete(self, reason):
        self.stop()
        await ws_manager.broadcast({"type": "training_complete", "data": {
            "reason": reason, "final_round": self.current_round,
            "session_id": self.session_id,
            "model_version": self.model_manager.current_version,
            "duration_seconds": time.time() - self.session_start_time,
        }})

    async def _run_round(self):
        if not self.is_training:
            return
        selected = self.get_online_registered()
        if len(selected) < self.config.min_clients:
            await self._complete("insufficient_clients")
            return
        self.client_updates.clear()
        self.client_metadata.clear()
        self.skipped_clients.clear()
        self.round_rejections.clear()
        self.round_participants = set(selected)
        self._finish_requested = False
        self._round_key = (self.session_id, self.current_round, self.model_manager.current_version)
        key = self._round_key
        await ws_manager.broadcast({"type": "round_started", "data": {
            "round": self.current_round, "total_rounds": self.config.max_rounds,
            "session_id": self.session_id,
        }})
        for cid in selected:
            if not self.is_training or self._round_key != key:
                return
            await self._request_update(cid)
        if not self.is_training or self._round_key != key:
            return
        # Capture identity before scheduling; round number alone repeats between sessions.
        self._timeout_task = asyncio.create_task(self._round_timeout(key))

    async def _request_update(self, client_id):
        await ws_manager.send_personal_message({"type": "update_requested", "data": {
            "round": self.current_round, "model_version": self.model_manager.current_version,
            "session_id": self.session_id, "config": {
                "local_epochs": self.config.local_epochs, "lr": self.config.learning_rate,
                "mu": self.config.mu, "dp_epsilon": self.config.dp_epsilon,
                "dp_delta": self.config.dp_delta, "max_grad_norm": self.config.max_grad_norm,
                "pseudo_label_threshold": self.config.pseudo_label_threshold,
                "pseudo_label_weight": self.config.pseudo_label_weight,
                "min_local_samples": self.config.min_local_samples,
            }}}, client_id)

    async def _round_timeout(self, key=None):
        key = key or self._round_key
        await asyncio.sleep(self.round_timeout_seconds)
        if self.is_training and key == self._round_key:
            await self._aggregate_and_advance(key)

    def _reject(self, reason):
        self.last_rejection_reason = reason
        self.round_rejections[reason] += 1
        self.metrics_store.record_rejection(reason)
        return False

    def _admissible(self, client_id, metadata):
        if not self.is_training or self._round_key is None or self._finish_requested:
            return "round_closed"
        if client_id not in self.round_participants:
            return "not_a_participant"
        # Round/version can repeat after an aborted or rejected session. Never
        # treat a missing session ID as a legacy-client validation bypass.
        if not metadata.get("session_id"):
            return "missing_session"
        if metadata["session_id"] != self.session_id:
            return "stale_session"
        if metadata.get("round") != self.current_round:
            return "stale_round"
        if metadata.get("base_model_version") != self.model_manager.current_version:
            return "stale_version"
        if client_id in self.client_updates or client_id in self.skipped_clients:
            return "duplicate_response"
        return ""

    def submit_client_update(self, client_id, weights, metadata):
        reason = self._admissible(client_id, metadata)
        if reason:
            return self._reject(reason)
        n = metadata.get("num_samples", 0)
        human, pseudo = metadata.get("human_labeled_samples", 0), metadata.get("pseudo_labeled_samples", 0)
        if (not isinstance(n, int) or not 0 < n <= self.config.max_client_samples
                or not isinstance(human, int) or not isinstance(pseudo, int)
                or min(human, pseudo) < 0 or human + pseudo != n
                or human + self.config.pseudo_label_weight * pseudo <= 0):
            return self._reject("sample_counts")
        if not (np.isfinite(metadata.get("local_loss", np.nan)) and metadata["local_loss"] >= 0
                and np.isfinite(metadata.get("local_accuracy", np.nan)) and 0 <= metadata["local_accuracy"] <= 1):
            return self._reject("invalid_local_metrics")
        valid, reason, norm = verify_integrity(weights, self.model_manager.global_weights)
        if not valid:
            return self._reject(reason)
        if self.trust_scorer and self.trust_scorer.get_score(client_id) <= 0:
            return self._reject("quarantined")
        self.client_updates[client_id] = [w.copy() for w in weights]
        self.client_metadata[client_id] = dict(metadata, delta_norm=norm)
        self.last_update_diagnostics[client_id] = {"delta_norm": norm}
        self.metrics_store.update_client_contribution(
            client_id, self.registered_clients.get(client_id, {}).get("nickname", client_id[:8]),
            n, metadata["local_accuracy"])
        self._schedule_if_complete()
        return True

    def skip_client_update(self, client_id, metadata):
        reason = self._admissible(client_id, metadata)
        if reason:
            return self._reject(reason)
        self.skipped_clients.add(client_id)
        self._schedule_if_complete()
        return True

    def _schedule_if_complete(self):
        if len(self.client_updates) + len(self.skipped_clients) >= len(self.round_participants):
            key = self._round_key
            self._finish_requested = True
            asyncio.create_task(self._aggregate_and_advance(key))

    def _robust_fedavg_aggregate(self):
        ids = sorted(self.client_updates)
        scalars = []
        for cid in ids:
            m = self.client_metadata[cid]
            trust = self.trust_scorer.get_score(cid) if self.trust_scorer else 1.0
            scalars.append((m["human_labeled_samples"] + self.config.pseudo_label_weight * m["pseudo_labeled_samples"]) * trust)
        return clipped_fedavg(self.model_manager.global_weights, [self.client_updates[c] for c in ids],
                              scalars, self.config.server_delta_clip_norm)

    async def _aggregate_and_advance(self, key=None):
        key = key or self._round_key
        async with self._aggregation_lock:
            if not self.is_training or key is None or key != self._round_key:
                return
            if len(self.client_updates) < self.config.min_clients:
                await self._complete("insufficient_usable_updates")
                return
            self._finish_requested = True
            # Immutable snapshot: disconnects never retract an observed update.
            current = [w.copy() for w in self.model_manager.global_weights]
            metadata = {cid: dict(m) for cid, m in self.client_metadata.items()}
            candidate = self._robust_fedavg_aggregate()
            before, after = await asyncio.to_thread(self._evaluate_pair, current, candidate)
            reason = candidate_decision(
                before, after,
                human_labels=any(m["human_labeled_samples"] > 0 for m in metadata.values()),
                baseline_f1=self._baseline_f1 if self._baseline_f1 is not None else float("nan"),
                max_f1_drop=self.config.max_global_f1_drop,
                min_unlabeled_gain=self.config.min_unlabeled_f1_improvement)
            # Stop/token rotation/session replacement while evaluation ran must win.
            if not self.is_training or key != self._round_key:
                return
            accepted = reason == "committed"
            if accepted:
                try:
                    self.model_manager.update_global_weights(candidate)
                except OSError:
                    logging.exception("Atomic checkpoint commit failed; old model retained")
                    accepted, reason = False, "persistence_failed"
            result = after if accepted else before
            available = usable_evaluation(result)
            metrics = RoundMetrics(
                round=self.current_round, timestamp=time.time(), num_clients=len(metadata),
                global_accuracy=result["accuracy"] if available else None,
                global_macro_f1=result["macro_f1"] if available else None,
                global_loss=result["loss"] if available else None,
                validation_available=available, accepted=accepted, decision=reason,
                model_version=self.model_manager.current_version,
                session_id=self.session_id, clip_norm=self.config.server_delta_clip_norm,
                total_samples=sum(m["num_samples"] for m in metadata.values()),
                client_contributions={cid: m["num_samples"] for cid, m in metadata.items()},
                candidate_evaluation=after, rejections=dict(self.round_rejections))
            try:
                atomic_write_json(data_path("output/latest_eval.json"),
                                  result | {"model_version": self.model_manager.current_version})
                self.metrics_store.log_round(metrics)
            except OSError:
                logging.exception("Telemetry persistence failed; stopping session. Atomic model version is %s",
                                  self.model_manager.current_version)
                await self._complete("telemetry_persistence_failed")
                return
            # Close identity BEFORE awaiting broadcasts, so late submissions cannot
            # be included in the next round or counted twice.
            self._round_key = None
            task = self._timeout_task
            if task and task is not asyncio.current_task() and not task.done():
                task.cancel()
            await ws_manager.broadcast({"type": "round_completed", "data": metrics.model_dump()})
            if not self.is_training or self.session_id != key[0]:
                return
            if self.current_round >= self.config.max_rounds:
                await self._complete("max_rounds_reached")
            else:
                self.current_round += 1
                await self._run_round()

    def _evaluate_pair(self, current, candidate):
        before = self._run_evaluation(current, False)
        after = self._run_evaluation(candidate, False)
        return before, after

    def _run_evaluation(self, weights=None, persist=True, model_version=None):
        try:
            if self._validation_data is None:
                directory = Path(self.model_manager.model_dir)
                with np.load(directory / "validation_features.npz", allow_pickle=False) as cache:
                    if tuple(str(v) for v in cache["label_names"].tolist()) != LABELS:
                        raise ValueError("Validation label order differs from deployed head")
                    digest = hashlib.sha256((directory / "base_model.tflite").read_bytes()).hexdigest()
                    if str(cache["backbone_sha256"].item()) != digest:
                        raise ValueError("Validation backbone hash differs from deployed backbone")
                    profile = str(cache["input_preprocessing"].item()) if "input_preprocessing" in cache else "legacy_double_normalization_v1"
                    if profile != self.model_manager.input_preprocessing:
                        raise ValueError("Validation preprocessing differs from head profile")
                    self._validation_data = (cache["features"].copy(), cache["labels"].copy())
            if self._baseline_f1 is None:
                # Anchor to the bundled deployment head, not to a moving
                # per-round floor that can erode by one tolerance every round.
                baseline_path = Path(self.model_manager.model_dir) / "baseline_metrics.json"
                import json
                baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
                if not isinstance(baseline, dict):
                    raise ValueError("Deployment baseline must be a JSON object")
                if baseline.get("backbone_sha256", self.model_manager.backbone_sha256) != self.model_manager.backbone_sha256:
                    raise ValueError("Deployment baseline backbone mismatch")
                if tuple(baseline.get("labels", LABELS)) != LABELS:
                    raise ValueError("Deployment baseline label order mismatch")
                if baseline.get("input_preprocessing", self.model_manager.input_preprocessing) != self.model_manager.input_preprocessing:
                    raise ValueError("Deployment baseline preprocessing mismatch")
                baseline_f1 = float(baseline["macro_f1"])
                if not np.isfinite(baseline_f1) or not 0 <= baseline_f1 <= 1:
                    raise ValueError("Invalid deployment baseline F1")
                self._baseline_f1 = baseline_f1
            report = evaluate(*self._validation_data, weights if weights is not None else self.model_manager.global_weights)
            report.update(available=True, labels=list(LABELS), task="single_label_multiclass",
                          model_version=model_version if model_version is not None else self.model_manager.current_version)
            if not usable_evaluation(report):
                raise ValueError("Non-finite evaluation")
            if persist:
                atomic_write_json(data_path("output/latest_eval.json"), report)
            return report
        except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, zipfile.BadZipFile) as exc:
            logging.error("Validation unavailable; model commits fail closed: %s", exc)
            report = {"available": False, "error": str(exc), "model_version": self.model_manager.current_version}
            if persist:
                atomic_write_json(data_path("output/latest_eval.json"), report)
            return report

    async def on_client_disconnected(self, client_id):
        # Preserve the round snapshot and accepted updates. A participant may
        # reconnect before the timeout; newcomers still wait for the next round.
        logging.info("Client %s disconnected; round snapshot retained", client_id[:8])
