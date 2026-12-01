"""Controlled cached-feature BOFL study, NOT the Android training path.

Run from the repository root: python -m experiments.bofl_benchmark

The input is the existing 4,952-row TFLite feature cache, not live phone data.
Its raw-image/group/preprocessing provenance is incomplete. New stratified row
splits do not undo that limitation or create an independent gallery benchmark.
W0 is fitted ONLY on a warm-start subset of train; neither the shipped MLP nor
its weights are used here. This module explicitly implements logits from
W0 + B @ A, with a frozen shared random A in the FFA-style and BOFL arms.

All three arms receive the same finite event schedule, client partitions and
per-job random streams. Each client has at most one job in flight. The naive
and frozen-A baselines immediately average each arriving stale factor endpoint
with the current server factors (equal server/client weights, no lag weight or
queue). Only BOFL forms K-item arrival buffers, attenuates stale deltas and gates
admission. This is a discrete-event Python study, not actual parallel phones,
wireless traces or an exact reproduction of FedBuff.

DP-related Gaussian perturbations use per-example joint gradient clipping and
replace-one/zCDP calibration for each fixed-size local job. Adaptive bounds are
post-processing of previously admitted NOISY deltas, never unaccounted private
norm quantiles. Seeded noise and diagnostic traces are for public-cache replay:
THIS IS NOT A PRIVATE DEPLOYMENT or an end-to-end DP guarantee.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform

# The reproducibility target is NumPy float64 on a single CPU BLAS thread.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

from experiments.privacy_reference import gaussian_sigma

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "server/models/validation_features.npz"
CACHE_SHA256 = "f6395c6420dae2c22011d726c6b12641b545828b57590b402f34576f8f67fee1"
ARMS = ("FedLoRA-Naive", "FFA-LoRA Baseline", "BOFL-Buffered-Gated")
FIELDS = ("arm", "seed", "test_accuracy", "test_macro_f1", "cross_term_error_frobenius",
          "effective_dp_noise_ratio", "attack_rejection_rate_tpr", "honest_false_rejection_rate_fpr", "final_val_loss")


@dataclass(frozen=True)
class Config:
    # Numeric defaults fixed before the first experiment; no performance tuning.
    seed: int = 2026
    split_seed: int = 711
    clients: int = 8
    dirichlet_alpha: float = 0.5
    rounds: int = 24                    # job budget = rounds * buffer_size; BOFL flushes
    buffer_size: int = 4
    max_delay: int = 6                  # synthetic service-time ticks, not seconds
    rank: int = 4
    batch_size: int = 96
    local_steps: int = 2
    learning_rate: float = 0.1
    clip: float = 1.0
    epsilon_per_job: float = 3.0
    delta_per_job: float = 1e-5
    warmup_fraction: float = 0.2        # stratified subset INSIDE train, not clients
    warmup_epochs: int = 30
    warmup_learning_rate: float = 0.01
    weight_decay: float = 0.001
    attack_fraction: float = 0.25
    alie_z: float = 1.0
    attack_scale: float = 8.0
    staleness_alpha: float = 1.0
    cosine_min: float = 0.0
    server_norm_multiplier: float = 3.0
    validation_tolerance: float = 1e-8
    history_ema: float = 0.8
    clip_quantile: float = 0.75
    clip_ema: float = 0.2

    def __post_init__(self):
        for key in ("seed", "split_seed", "clients", "rounds", "buffer_size", "max_delay", "rank",
                    "batch_size", "local_steps", "warmup_epochs"):
            value = getattr(self, key)
            if not isinstance(value, int) or value < (0 if key in {"seed", "split_seed"} else 1):
                raise ValueError(f"Invalid integer {key}")
        if self.clients < 2 or self.rank >= 7:
            raise ValueError("Need >=2 clients and a genuinely low-rank classifier (rank < 7)")
        numeric = [v for v in asdict(self).values() if isinstance(v, (int, float))]
        if not all(math.isfinite(v) for v in numeric):
            raise ValueError("Configuration must be finite")
        for key in ("dirichlet_alpha", "learning_rate", "clip", "epsilon_per_job", "warmup_learning_rate",
                    "server_norm_multiplier"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if not (0 < self.delta_per_job < 1 and 0 < self.warmup_fraction < 0.5 and 0 <= self.attack_fraction < 0.5
                and 0 < self.clip_quantile < 1 and 0 < self.clip_ema <= 1 and 0 <= self.history_ema < 1
                and -1 <= self.cosine_min <= 1 and self.staleness_alpha >= 0 and self.alie_z >= 0
                and self.attack_scale >= 1 and self.validation_tolerance >= 0 and self.weight_decay >= 0):
            raise ValueError("Invalid fraction, privacy, gate or attack configuration")


def rng_for(seed: int, stream: int, *identifiers: int):
    return np.random.default_rng(np.random.SeedSequence([seed, stream, *identifiers]))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_digest(*arrays) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.asarray(array, dtype="<f8").tobytes())
    return digest.hexdigest()


def stratified_split(y, seed):
    """Disjoint 60/20/remainder split of row IDs, independently per class."""
    rng = rng_for(seed, 1)
    pieces = [[], [], []]
    for label in range(7):
        indices = rng.permutation(np.flatnonzero(y == label))
        a, b = int(0.6 * len(indices)), int(0.8 * len(indices))
        for destination, chunk in zip(pieces, (indices[:a], indices[a:b], indices[b:])):
            destination.extend(chunk.tolist())
    return tuple(np.asarray(sorted(part), dtype=np.int64) for part in pieces)


def dirichlet_partition(indices, labels, config):
    """Partition client-train rows once; never duplicate rows across clients."""
    rng = rng_for(config.seed, 2)
    for attempt in range(1000):
        clients = [[] for _ in range(config.clients)]
        for label in range(7):
            rows = rng.permutation(indices[labels[indices] == label])
            counts = rng.multinomial(len(rows), rng.dirichlet(np.full(config.clients, config.dirichlet_alpha)))
            for destination, chunk in zip(clients, np.split(rows, np.cumsum(counts)[:-1])):
                destination.extend(chunk.tolist())
        if min(map(len, clients)) >= 8:
            return [np.asarray(sorted(c), dtype=np.int64) for c in clients], attempt + 1
    raise ValueError("Could not partition with >=8 rows per client; change clients/Dirichlet alpha explicitly")


def load_data(config):
    if sha256(CACHE) != CACHE_SHA256:
        raise ValueError("Feature cache differs from the audited input; no silent replacement")
    with np.load(CACHE, allow_pickle=False) as data:
        raw, y = data["features"].astype(np.float64), data["labels"].copy()
        labels = data["label_names"].tolist()
        backbone_hash = str(data["backbone_sha256"].item())
    if raw.shape != (4952, 1024) or y.shape != (4952,) or not np.isfinite(raw).all():
        raise ValueError("Unexpected cached features/labels")
    if np.any((y < 0) | (y >= 7)) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Invalid cached labels")
    # Hash each complete float32 row: prohibit exact feature duplicates across
    # new splits. This cannot detect near-duplicate images or shared subjects.
    row_hashes = [hashlib.sha256(row.astype("<f4").tobytes()).hexdigest() for row in raw]
    if len(set(row_hashes)) != len(raw):
        raise ValueError("Exact duplicate features need grouped splitting, not row-wise splitting")
    train, val, test = stratified_split(y, config.split_seed)
    warm, client_train = [], []
    rng = rng_for(config.split_seed, 3)
    for label in range(7):
        rows = rng.permutation(train[y[train] == label])
        n = max(1, int(len(rows) * config.warmup_fraction))
        warm.extend(rows[:n].tolist())
        client_train.extend(rows[n:].tolist())
    warm, client_train = np.asarray(sorted(warm)), np.asarray(sorted(client_train))
    # No validation/test statistics, shipped MLP weights or raw-RGB relabeling.
    mean, scale = raw[train].mean(axis=0), raw[train].std(axis=0)
    scale = np.where(scale < 1e-5, 1.0, scale)
    x = (raw - mean) / scale
    partitions, attempts = dirichlet_partition(client_train, y, config)
    metadata = {
        "cache_path": "server/models/validation_features.npz", "cache_sha256": CACHE_SHA256,
        "backbone_sha256": backbone_hash, "labels": labels, "raw_feature_shape": list(raw.shape),
        "train_indices": train.tolist(), "validation_indices": val.tolist(), "test_indices": test.tolist(),
        "warm_start_indices": warm.tolist(), "client_partitions": [p.tolist() for p in partitions],
        "partition_attempts": attempts, "client_class_counts": [np.bincount(y[p], minlength=7).tolist() for p in partitions],
        "normalization": "Per-feature mean/std fitted on train only; std <1e-5 replaced by 1; NOT an Android preprocessing change",
        "exact_duplicate_features": 0, "standardization_sha256": array_digest(mean, scale),
        "limitations": ["Legacy raw-image, source-label and preprocessing provenance is incomplete",
                        "Row splits cannot establish subject/near-duplicate independence",
                        "Cache has prior model-selection use; this is internal cached-feature verification, not an untouched gallery benchmark"],
    }
    return x, y, warm, val, test, partitions, metadata


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def evaluate(x, y, w, bias):
    logits = x @ w.T + bias
    shifted = logits - logits.max(axis=1, keepdims=True)
    prediction = logits.argmax(axis=1)
    loss = float(np.mean(np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(y)), y]))
    cm = np.bincount(y * 7 + prediction, minlength=49).reshape(7, 7)
    tp = np.diag(cm)
    den = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.divide(2 * tp, den, out=np.zeros(7, dtype=np.float64), where=den != 0)
    return {"loss": loss, "accuracy": float(np.mean(prediction == y)), "macro_f1": float(f1.mean())}


def fit_base(x, y, config):
    """Common frozen W0/bias fitted on the disjoint train warm-start subset."""
    w, bias = np.zeros((7, x.shape[1])), np.zeros(7)
    m, v = [np.zeros_like(w), np.zeros_like(bias)], [np.zeros_like(w), np.zeros_like(bias)]
    for step in range(1, config.warmup_epochs + 1):
        error = softmax(x @ w.T + bias)
        error[np.arange(len(y)), y] -= 1
        gradients = [error.T @ x / len(y) + config.weight_decay * w, error.mean(axis=0)]
        for k, parameter in enumerate((w, bias)):
            m[k] = 0.9 * m[k] + 0.1 * gradients[k]
            v[k] = 0.999 * v[k] + 0.001 * gradients[k] ** 2
            parameter -= config.warmup_learning_rate * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
    return w, bias


def clipped_gradients(x, y, w0, bias, b, a, clip, train_a):
    """Exact joint per-example L2 clipping without an n*r*d tensor allocation."""
    hidden = x @ a.T
    error = softmax(x @ w0.T + hidden @ b.T + bias)
    error[np.arange(len(y)), y] -= 1
    # ||outer(error,h)||² + ||outer(error@B,x)||² is the joint norm².
    v = error @ b
    squared = np.sum(error ** 2, axis=1) * np.sum(hidden ** 2, axis=1)
    if train_a:
        squared += np.sum(v ** 2, axis=1) * np.sum(x ** 2, axis=1)
    norms = np.sqrt(squared)
    scales = np.minimum(1.0, clip / np.maximum(norms, 1e-30))
    gb = (error * scales[:, None]).T @ hidden / len(y)
    ga = (v * scales[:, None]).T @ x / len(y) if train_a else np.zeros_like(a)
    return gb, ga, float(np.mean(norms > clip))


def train_local(x, y, w0, bias, b, a, clip, train_a, job_id, config):
    current_b, current_a = b.copy(), a.copy()
    sigma = gaussian_sigma(config.epsilon_per_job, config.delta_per_job, clip, len(y), config.local_steps)
    diagnostics = []
    for step in range(config.local_steps):
        gb, ga, fraction = clipped_gradients(x, y, w0, bias, current_b, current_a, clip, train_a)
        # B uses the SAME standard-normal stream across all arms. Extra A noise
        # is independently drawn only for the trainable-(B,A) arm.
        nb = rng_for(config.seed, 10, job_id, step).normal(0, sigma, gb.shape)
        na = rng_for(config.seed, 11, job_id, step).normal(0, sigma, ga.shape) if train_a else np.zeros_like(a)
        clean_b = current_b - config.learning_rate * gb
        clean_a = current_a - config.learning_rate * ga
        noised_b = clean_b - config.learning_rate * nb
        noised_a = clean_a - config.learning_rate * na
        clean_delta = clean_b @ clean_a - current_b @ current_a
        effective_noise = noised_b @ noised_a - clean_b @ clean_a
        diagnostics.append({"sigma_per_coordinate": sigma, "clip_bound": clip,
                            "clipped_example_fraction": fraction,
                            "effective_signal_squared_frobenius": float(np.sum(clean_delta ** 2)),
                            "effective_noise_squared_frobenius": float(np.sum(effective_noise ** 2))})
        current_b, current_a = noised_b, noised_a
    return current_b - b, current_a - a, diagnostics


def make_schedule(config):
    """One independent service-time stream/client; identical jobs in every arm."""
    import heapq
    available = [(0, cid) for cid in range(config.clients)]
    heapq.heapify(available)
    rng = rng_for(config.seed, 4)
    malicious = set(range(config.clients - int(config.clients * config.attack_fraction), config.clients))
    jobs, attack_counter = [], 0
    for identifier in range(config.rounds * config.buffer_size):
        start, cid = heapq.heappop(available)
        duration = int(rng.integers(1, config.max_delay + 1))
        attack = "honest"
        if cid in malicious:
            attack = ("alie", "scaling", "sign_flip")[attack_counter % 3]
            attack_counter += 1
        jobs.append({"job_id": identifier, "client_id": cid, "dispatch_tick": start,
                     "arrival_tick": start + duration, "attack": attack})
        heapq.heappush(available, (start + duration + 1, cid))
    return jobs


def inject_attacks(packets, config, peers=None):
    """Oracle ALIE-style mean+z*std, or scaling/sign-flip of noisy deltas.

    The event loop supplies up to M most recent already-arrived honest messages.
    This oracle knowledge is NOT available to the gate. No future arrivals are
    read or awaited. With no peer, use the packet's counterfactual benign delta.
    The default peer selection supports standalone attack-construction tests.
    """
    if peers is None:
        peers = [p for p in packets if p["job"]["attack"] == "honest"]
    peers = peers or packets
    vectors = [np.concatenate((p["db"].ravel(), p["da"].ravel())) for p in peers]
    mu, std = np.mean(vectors, axis=0), np.std(vectors, axis=0)
    for packet in packets:
        kind = packet["job"]["attack"]
        db, da = packet["db"], packet["da"]
        if kind == "alie":
            vector = mu + config.alie_z * std
            packet["db"] = vector[:db.size].reshape(db.shape).copy()
            packet["da"] = vector[db.size:].reshape(da.shape).copy()
        elif kind in {"scaling", "sign_flip"}:
            scale = config.attack_scale * (-1 if kind == "sign_flip" else 1)
            packet["db"], packet["da"] = db * scale, da * scale


def cross_term(b, a, dbs, das, weights):
    """Measure mean(endpoint products) minus product(mean endpoint factors).

    Each endpoint is (b + weight*db, a + weight*da). BOFL supplies K rebased
    stale deltas, zeroing rejected weights without renormalizing. An unbuffered
    baseline supplies two endpoints: current server (zero offset), and the
    arriving stale local factors (offset from current server). Thus this is an
    actual-operator diagnostic in both protocols, not a counterfactual batch.
    Shared frozen A gives zero up to measured floating-point error.
    """
    endpoints = [(b + w * db, a + w * da) for db, da, w in zip(dbs, das, weights)]
    mean_b = np.mean([u for u, _ in endpoints], axis=0)
    mean_a = a.copy() if all(not np.any(da) for da in das) else np.mean([v for _, v in endpoints], axis=0)
    exact = np.mean([u @ v for u, v in endpoints], axis=0)
    return float(np.linalg.norm(exact - mean_b @ mean_a)), mean_b, mean_a


def lag_weight(tau, alpha):
    if tau < 0 or alpha < 0:
        raise ValueError("Staleness and exponent must be nonnegative")
    return (1.0 + tau) ** (-alpha)


def admission_gate(delta_b, reference, current_b, a, w0, bias, val_x, val_y, weight, clip, config):
    """No ground-truth attack labels, clean gradients or test rows enter here."""
    norm, ref_norm = float(np.linalg.norm(delta_b)), float(np.linalg.norm(reference))
    cosine = float(np.vdot(delta_b, reference) / max(norm * ref_norm, 1e-30))
    limit = config.server_norm_multiplier * config.local_steps * config.learning_rate * clip
    before = evaluate(val_x, val_y, w0 + current_b @ a, bias)["loss"]
    after = evaluate(val_x, val_y, w0 + (current_b + weight * delta_b) @ a, bias)["loss"]
    checks = {"finite": bool(np.isfinite(delta_b).all()), "norm": norm <= limit,
              "cosine": cosine >= config.cosine_min, "validation": after <= before + config.validation_tolerance}
    return all(checks.values()), {"norm": norm, "norm_limit": limit, "cosine": cosine,
                                "validation_loss_before": before, "validation_loss_candidate": after,
                                "checks": checks, "reason": ",".join(k for k,v in checks.items() if not v) or "admitted"}


def run_arm(arm, config, x, y, val, test, partitions, w0, bias, a0, schedule):
    train_a, gated = arm == ARMS[0], arm == ARMS[2]
    b, a = np.zeros((7, config.rank)), a0.copy()
    clip, history, server_step, arrivals_processed = config.clip, None, 0, 0
    buffer, in_flight, events, rounds, honest_history = [], {}, [], [], []
    dispatches, arrivals = {}, {}
    for job in schedule:
        dispatches.setdefault(job["dispatch_tick"], []).append(job)
        arrivals.setdefault(job["arrival_tick"], []).append(job)
    honest_noise_sq = honest_signal_sq = 0.0
    initial_val, initial_test = evaluate(x[val], y[val], w0, bias), evaluate(x[test], y[test], w0, bias)

    def apply_packets(packets, tick):
        nonlocal b, a, clip, history, server_step, arrivals_processed
        pre_b, pre_a, pre_clip = b.copy(), a.copy(), clip
        if gated:
            val_error = softmax(x[val] @ (w0 + b @ a).T + bias)
            val_error[np.arange(len(val)), y[val]] -= 1
            fallback_direction = -(val_error.T @ (x[val] @ a.T) / len(val))
            reference = history if history is not None and np.linalg.norm(history) > 1e-20 else fallback_direction
        elif len(packets) != 1:
            raise AssertionError("Unbuffered baseline must apply each arrival immediately")
        weights, observed_norms, event_indices = [], [], []
        for packet in packets:
            job, db, da = packet["job"], packet["db"], packet["da"]
            tau = server_step - packet["base_step"]
            weight = lag_weight(tau, config.staleness_alpha) if gated else 1.0
            if not train_a and np.any(da):
                raise AssertionError("Attack changed a frozen basis")
            if gated:
                accepted, diagnostics = admission_gate(db, reference, b, a, w0, bias, x[val], y[val],
                                                       weight, packet["clip"], config)
            else:
                accepted = True
                diagnostics = {"norm": float(np.linalg.norm(db)), "checks": {}, "reason": "no_gate"}
            weights.append(weight if accepted else 0.0)
            if accepted:
                observed_norms.append(float(np.linalg.norm(db)) / (config.learning_rate * config.local_steps))
            event_indices.append(len(events))
            events.append(dict(job, server_round=server_step + 1, base_server_step=packet["base_step"],
                               aggregation_tick=tick, buffer_wait_ticks=tick-job["arrival_tick"],
                               aggregation_size=len(packets), staleness=tau, staleness_weight=weight,
                               effective_aggregation_coefficient=(weight / len(packets) if gated else 0.5) if accepted else 0.0,
                               accepted=accepted, diagnostics=diagnostics, launch_clip_bound=packet["clip"],
                               num_samples=packet["num_samples"], sample_indices_sha256=packet["sample_indices_sha256"],
                               alie_reference_job_ids=packet["alie_reference_job_ids"],
                               dispatch_to_aggregation_model_drift_frobenius=float(np.linalg.norm(pre_b @ pre_a - packet["base_product"])),
                               update_sha256=array_digest(db, da), dp_steps=packet["dp_steps"]))
        if gated:
            gap, proposed_b, proposed_a = cross_term(b, a, [p["db"] for p in packets], [p["da"] for p in packets], weights)
        else:
            # Equal factor average of current server and the actual arriving
            # stale local endpoint. No arrival buffer, staleness attenuation,
            # artificial future cohort, or K=1 zero-gap sleight of hand.
            packet = packets[0]
            endpoint_db = packet["base_b"] + packet["db"] - b
            endpoint_da = packet["base_a"] + packet["da"] - a
            gap, proposed_b, proposed_a = cross_term(b, a, [np.zeros_like(b), endpoint_db],
                                                    [np.zeros_like(a), endpoint_da], [1.0, 1.0])
        aggregate_rejected = False
        if gated:
            final_check = evaluate(x[val], y[val], w0 + proposed_b @ proposed_a, bias)["loss"]
            aggregate_rejected = final_check > evaluate(x[val], y[val], w0 + b @ a, bias)["loss"] + config.validation_tolerance
        if aggregate_rejected:
            for index in event_indices:
                events[index]["accepted"] = False
                events[index]["effective_aggregation_coefficient"] = 0.0
                events[index]["diagnostics"]["reason"] = "aggregate_validation"
            weights, observed_norms = [0.0] * len(packets), []
            gap, proposed_b, proposed_a = cross_term(b, a, [p["db"] for p in packets], [p["da"] for p in packets], weights)
        b, a = proposed_b, proposed_a
        if gated:
            direction = b - pre_b
            if np.linalg.norm(direction) > 1e-20:
                history = direction if history is None else config.history_ema * history + (1-config.history_ema) * direction
            if observed_norms:
                # Received, DP-perturbed, admitted payloads only. Neither oracle
                # labels nor pre-noise per-example norms drive adaptation.
                quantile = float(np.quantile(observed_norms, config.clip_quantile))
                clip = float(np.clip((1-config.clip_ema)*clip + config.clip_ema*quantile,
                                     config.clip / 4, config.clip * 4))
        arrivals_processed += len(packets)
        validation, testing = evaluate(x[val], y[val], w0 + b @ a, bias), evaluate(x[test], y[test], w0 + b @ a, bias)
        rounds.append({"round": server_step+1, "arrivals_processed": arrivals_processed,
                       "aggregation_tick": tick, "aggregation_size": len(packets),
                       "validation": validation, "test": testing, "cross_term_error_frobenius": gap,
                       "clip_before": pre_clip, "clip_after": clip, "admitted": int(sum(w>0 for w in weights)),
                       "aggregate_validation_rejected": bool(aggregate_rejected),
                       "model_sha256": array_digest(b, a)})
        server_step += 1

    for tick in sorted(set(dispatches) | set(arrivals)):
        # Fixed arrivals-before-dispatch order, with job-ID tie breaks. Attacks
        # are injected on arrival in ALL arms using only previously arrived
        # honest messages. In particular, an unbuffered ALIE packet never waits
        # for an oracle future cohort. Only the injector can read honesty labels.
        for job in sorted(arrivals.get(tick, []), key=lambda j:j["job_id"]):
            packet = in_flight.pop(job["job_id"])
            peers = honest_history[-config.clients:]
            packet["alie_reference_job_ids"] = ([p["job"]["job_id"] for p in peers] or [job["job_id"]]) if job["attack"] == "alie" else []
            inject_attacks([packet], config, peers=peers)
            if job["attack"] == "honest":
                honest_history.append(packet)
                honest_history = honest_history[-config.clients:]
            if gated:
                buffer.append(packet)
                if len(buffer) == config.buffer_size:
                    apply_packets(buffer, tick)
                    buffer.clear()
            else:
                apply_packets([packet], tick)
        for job in sorted(dispatches.get(tick, []), key=lambda j:j["job_id"]):
            rows = partitions[job["client_id"]]
            batch = rng_for(config.seed, 5, job["job_id"]).choice(rows, min(config.batch_size, len(rows)), replace=False)
            db, da, dp_steps = train_local(x[batch], y[batch], w0, bias, b, a, clip, train_a, job["job_id"], config)
            if job["attack"] == "honest":
                honest_noise_sq += sum(s["effective_noise_squared_frobenius"] for s in dp_steps)
                honest_signal_sq += sum(s["effective_signal_squared_frobenius"] for s in dp_steps)
            in_flight[job["job_id"]] = {"job": job, "db": db, "da": da, "base_step": server_step,
                                        "base_b": b.copy(), "base_a": a.copy(), "base_product": b @ a,
                                        "clip": clip, "dp_steps": dp_steps, "num_samples": len(batch),
                                        "sample_indices_sha256": hashlib.sha256(batch.astype("<i8").tobytes()).hexdigest()}
    expected_steps = config.rounds if gated else len(schedule)
    if buffer or in_flight or len(rounds) != expected_steps or arrivals_processed != len(schedule):
        raise AssertionError("Incomplete discrete-event schedule")
    attacks = [e for e in events if e["attack"] != "honest"]
    honest = [e for e in events if e["attack"] == "honest"]
    row = {"arm": arm, "seed": config.seed, "test_accuracy": rounds[-1]["test"]["accuracy"],
           "test_macro_f1": rounds[-1]["test"]["macro_f1"],
           "cross_term_error_frobenius": max(r["cross_term_error_frobenius"] for r in rounds),
           "effective_dp_noise_ratio": math.sqrt(honest_noise_sq / max(honest_signal_sq, 1e-30)),
           "attack_rejection_rate_tpr": sum(not e["accepted"] for e in attacks)/len(attacks) if attacks else None,
           "honest_false_rejection_rate_fpr": sum(not e["accepted"] for e in honest)/len(honest) if honest else None,
           "final_val_loss": rounds[-1]["validation"]["loss"]}
    return {"arm": arm, "initial_validation": initial_val, "initial_test": initial_test,
            "protocol": {"buffer_size": config.buffer_size if gated else 1,
                         "aggregation": "mean lag-weighted rebased stale deltas" if gated else "equal current-server / stale-client factor average",
                         "lag_weighting": gated, "server_updates": len(rounds)},
            "rounds": rounds, "events": events, "metrics": row,
            "honest_effective_noise_energy": honest_noise_sq, "honest_effective_signal_energy": honest_signal_sq}


def run_experiment(config=Config()):
    x, y, warm, val, test, partitions, dataset = load_data(config)
    w0, bias = fit_base(x[warm], y[warm], config)
    # Orthonormal rows make fixed-basis B norms equal effective BA norms.
    q, _ = np.linalg.qr(rng_for(config.seed, 6).normal(size=(x.shape[1], config.rank)))
    a0 = q.T.copy()
    schedule = make_schedule(config)
    arms = [run_arm(name, config, x, y, val, test, partitions, w0, bias, a0, schedule) for name in ARMS]
    trace = {"schema_version": 2, "purpose": "Controlled Python cached-feature multi-client benchmark; NOT live Android/phone experiments",
             "config": asdict(config), "dataset": dataset, "schedule": schedule,
             "source_sha256": {name: sha256(ROOT/name) for name in
                               ("experiments/bofl_benchmark.py", "experiments/privacy_reference.py", "experiments/bofl_plots.py")},
             "model": {"formula": "logits = x @ (W0 + B @ A).T + frozen_bias", "rank": config.rank,
                       "A_shape": list(a0.shape), "B_shape": [7, config.rank], "W0_sha256": array_digest(w0, bias),
                       "A0_sha256": array_digest(a0), "W0_training": "Train-only warm-start subset; disjoint from client, validation and test rows",
                       "basis_refresh": False, "android_model_weights_used": False},
             "metric_definitions": {
                 "cross_term_error_frobenius": "Maximum actual-aggregation Frobenius gap between mean(endpoint products) and product(mean endpoint factors). Baselines: equal current-server/stale-client pair per immediate arrival; BOFL: K weighted rebased endpoints AFTER final gate decisions. Trace retains each gap; different operator sizes are explicit, not a matched-cohort magnitude comparison",
                 "effective_dp_noise_ratio": "sqrt(sum honest same-step effective-W noise energy / sum honest clipped noiseless effective-W step energy), pre-attack/pre-gate; not empirical epsilon",
                 "attack_rejection_rate_tpr": "All finally rejected injected ALIE/scaling/sign-flip arrivals / all injected attack arrivals",
                 "honest_false_rejection_rate_fpr": "All finally rejected honest arrivals / all honest arrivals",
                 "staleness": "Arm-specific server-update count at aggregation minus count captured at dispatch; baselines update per arrival, BOFL per K-arrival flush; no-op BOFL flushes still advance version. Not elapsed wall-clock time",
                 "aggregation": "Baselines UNBUFFERED: immediately average current server factors and arriving stale local factors equally (no staleness weight). BOFL ONLY: K-item buffers, mean weighted stale FACTOR DELTAS rebased to current factors; lag weights=(1+tau)^-alpha, rejected terms=0, denominator stays K (not renormalized)",
                 "attack": "ALIE-style oracle mean+z*coordinate std of up to M most recent already-arrived honest DP deltas (own benign fallback if none), injected on arrival before buffering in every arm; scaling/sign-flip multiply own DP deltas",
                 "adaptive_clipping": "EMA of 75th percentile (configurable) of previously admitted DP-delta norms/(lr*steps), bounded to [initial C/4,4C]; no raw private norm quantile",
             },
             "privacy_scope": "Seeded Gaussian mechanism stress test, not a private release: public-cache replay, raw diagnostics, counts, partitioning and warm-start are outside any end-to-end DP claim. Production SecureRandom is unchanged.",
             "environment": {"python": platform.python_version(), "numpy": np.__version__,
                             "numpy_distribution": importlib.metadata.version("numpy"), "numeric_dtype": "float64",
                             "blas_threads_requested": {k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")}},
             "arms": arms}
    return trace


def write_results(trace, output_dir):
    output_dir = Path(output_dir).resolve()
    for forbidden in (ROOT / "server", ROOT / "android"):
        if output_dir == forbidden or forbidden in output_dir.parents:
            raise ValueError("Stage 2 never writes Stage 1 models/source/state")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path, trace_path = output_dir / "bofl_ablation_metrics.csv", output_dir / "bofl_trace.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for arm in trace["arms"]:
            writer.writerow({key: (format(value, ".6g") if isinstance(value,float) else value)
                             for key,value in arm["metrics"].items()})
    trace_path.write_text(json.dumps(trace, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return csv_path, trace_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rounds", type=int, default=24, help="BOFL flush count; every arm receives rounds*4 jobs")
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--plots-dir", type=Path, help="Also render the two SVG figures from saved CSV/JSON")
    args = parser.parse_args()
    try:
        config = Config(seed=args.seed, rounds=args.rounds, clients=args.clients)
        trace = run_experiment(config)
        csv_path, trace_path = write_results(trace, args.output_dir)
        if args.plots_dir:
            from experiments.bofl_plots import render
            render(csv_path, trace_path, args.plots_dir)
    except ValueError as exc:
        parser.error(str(exc))
    print(csv_path.read_text(), end="")
    print(f"Trace: {trace_path}\nScope: controlled cached-feature experiment, not phone accuracy or a private deployment.")


if __name__ == "__main__":
    main()
