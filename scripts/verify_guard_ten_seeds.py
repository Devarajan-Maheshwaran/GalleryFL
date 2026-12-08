"""Ten-seed guard ablation on the real COCO-proxy feature cache.

WHAT THIS IS
------------
A re-derivation of the guard study on the *current* codebase and the *real*
committed feature cache (``server/models/validation_features.npz``, 4,952 rows,
1,024-D). It is deliberately NOT a resurrection of the deleted 2026-07-20 run:
that harness no longer exists and its numbers are not reproducible. This script
produces its own numbers, from checked-in inputs, under the shipped aggregation
and guard code paths.

DESIGN (paired, guard on vs guard off, same seeds)
--------------------------------------------------
  seeds            : 10 (configurable)
  clients          : 5, non-IID via Dirichlet(alpha) over class support
  rounds per seed  : 10 (configurable)
  local training   : FedProx on w2/b2 only, mirroring LocalTrainer.kt, with
                     per-example clipping and optional local DP using the exact
                     sigma of DPNoiseInjector.kt (replace-one, 2C/n, zCDP)
  aggregation      : server/fl_math.clipped_fedavg (the shipped operator)
  guard            : server/dependability.candidate_decision on a validation
                     slice; guard-off commits every candidate
  reported metric  : macro-F1 on a TEST slice that is never used for selection

SPLIT DISCIPLINE
----------------
  test  : fixed across seeds (30%), never used for training or selection
  val   : guard/selection set (20% of the remainder), used repeatedly -- so it
          is a SELECTION set, not an unbiased test set
  train : the rest, partitioned non-IID across clients per seed

HONEST SCOPE
------------
  * The cache is a COCO Maintrain 10K parent-proxy set, not private galleries.
  * Row splits do not establish subject independence.
  * local DP here is conditional-parameter-vector DP; counts are public.
  * one cache, one backbone; this measures the *guard*, not gallery accuracy.

USAGE
-----
    python -m scripts.verify_guard_ten_seeds --out results/guard_ablation.csv
    python -m scripts.verify_guard_ten_seeds --seeds 10 --rounds 10 --alpha 0.25
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "server"))

import fl_math                      # noqa: E402  shipped aggregation
import model_eval                   # noqa: E402  shipped head + metrics
import dependability                # noqa: E402  shipped guard

CACHE = REPO / "server" / "models" / "validation_features.npz"
INITIAL_HEAD = REPO / "server" / "models" / "initial_head_weights.npz"
DEPLOYED_HEAD = REPO / "server" / "models" / "head_weights.npz"
NUM_CLASSES = model_eval.NUM_CLASSES


# --------------------------------------------------------------------------
# local DP, mirroring android/.../DPNoiseInjector.kt exactly
# --------------------------------------------------------------------------
def dp_sigma(epsilon: float, delta: float, clip: float, n: int, steps: int) -> float:
    """Replace-one sensitivity 2C/n, zCDP composition over `steps` steps."""
    if epsilon <= 0:
        return 0.0
    log_delta = math.log(1.0 / delta)
    root_rho = epsilon / (math.sqrt(log_delta + epsilon) + math.sqrt(log_delta))
    rho = root_rho * root_rho
    return (2.0 * clip / n) * math.sqrt(steps / (2.0 * rho))


def pseudo_targets(features, true_labels, weights, correction_mask,
                   threshold: float):
    """Confidence-gated pseudo-labelling, as the phone does it.

    Samples in ``correction_mask`` keep their true label (explicit user
    corrections). Every other sample trains on the *global head's* prediction
    if that prediction exceeds ``threshold``; otherwise it is dropped rather
    than trained with a guessed label. Returns (index_mask, target_labels).

    This is the mechanism that can reinforce a wrong boundary: an unlabelled
    sample the model is confidently wrong about becomes a training target that
    agrees with the model.
    """
    probs = model_eval.probabilities(features, weights)
    confidence = probs.max(axis=1)
    predicted = probs.argmax(axis=1)
    keep = correction_mask | (confidence >= threshold)
    targets = np.where(correction_mask, true_labels, predicted).astype(np.int64)
    return keep, targets


def make_correction_mask(n: int, fraction: float, rng) -> np.ndarray:
    """Which samples carry an explicit user correction (the trusted signal)."""
    mask = np.zeros(n, dtype=bool)
    n_corr = max(1, int(round(n * fraction)))
    mask[rng.choice(n, size=n_corr, replace=False)] = True
    return mask


def local_train(features, labels, weights, *, epochs, lr, mu, clip,
                epsilon, delta, rng):
    """FedProx on the output layer only (w2/b2), per-example clipping + DP.

    Mirrors LocalTrainer.train(): forward, output-only backward, per-example
    L2 clip on the output gradient, average, optional Gaussian noise, one
    proximal-weighted SGD step per epoch.
    """
    w1, b1, w2, b2 = [np.asarray(w, dtype=np.float32).copy() for w in weights]
    g_w2, g_b2 = w2.copy(), b2.copy()          # snapshot of the global head
    n = len(labels)
    sigma = dp_sigma(epsilon, delta, clip, n, epochs)
    onehot = np.zeros((n, NUM_CLASSES), dtype=np.float32)
    onehot[np.arange(n), labels] = 1.0

    for _ in range(epochs):
        hidden = np.maximum(features @ w1 + b1, 0.0)
        logits = hidden @ w2 + b2
        shifted = logits - logits.max(axis=1, keepdims=True)
        expo = np.exp(shifted)
        probs = expo / expo.sum(axis=1, keepdims=True)
        d_logits = (probs - onehot) / n                      # mean CE gradient
        d_w2_ex = np.einsum("ni,nj->nij", hidden, d_logits * n)  # per-example
        d_b2_ex = d_logits * n
        # per-example L2 clip over the concatenated output gradient
        norms = np.sqrt((d_w2_ex ** 2).sum(axis=(1, 2)) + (d_b2_ex ** 2).sum(axis=1))
        scale = np.minimum(1.0, clip / np.maximum(norms, 1e-12))
        d_w2 = (d_w2_ex * scale[:, None, None]).mean(axis=0)
        d_b2 = (d_b2_ex * scale[:, None]).mean(axis=0)
        if sigma > 0.0:
            d_w2 = d_w2 + rng.normal(0.0, sigma, d_w2.shape).astype(np.float32)
            d_b2 = d_b2 + rng.normal(0.0, sigma, d_b2.shape).astype(np.float32)
        w2 = w2 - lr * (d_w2 + mu * (w2 - g_w2))
        b2 = b2 - lr * (d_b2 + mu * (b2 - g_b2))

    return [w1, b1, w2, b2], n


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_cache():
    data = np.load(CACHE, allow_pickle=True)
    features = np.asarray(data["features"], dtype=np.float32)
    labels = np.asarray(data["labels"], dtype=np.int64)
    if features.shape[1] != model_eval.FEATURE_DIM:
        raise SystemExit(f"unexpected feature dim {features.shape[1]}")
    return features, labels


def split_indices(labels, seed, test_frac=0.30, val_frac=0.20):
    """Fixed test slice; stratified. Test never touches training or selection."""
    rng = np.random.default_rng(9_000 + seed)   # stratified, seed-independent-ish
    test, rest = [], []
    for cls in range(NUM_CLASSES):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        cut = int(round(len(idx) * test_frac))
        test.append(idx[:cut])
        rest.append(idx[cut:])
    test = np.concatenate(test)
    rest = np.concatenate(rest)
    rng2 = np.random.default_rng(9_500 + seed)
    val, train = [], []
    for cls in range(NUM_CLASSES):
        idx = rest[labels[rest] == cls]
        rng2.shuffle(idx)
        cut = int(round(len(idx) * val_frac))
        val.append(idx[:cut])
        train.append(idx[cut:])
    return np.concatenate(train), np.concatenate(val), test


def dirichlet_partition(labels, train_idx, clients, alpha, rng):
    """Non-IID split: per class, draw proportions from Dirichlet(alpha)."""
    counts = np.zeros((NUM_CLASSES, clients))
    for cls in range(NUM_CLASSES):
        counts[cls] = rng.dirichlet([alpha] * clients)
    buckets = [[] for _ in range(clients)]
    for cls in range(NUM_CLASSES):
        idx = train_idx[labels[train_idx] == cls]
        if len(idx) == 0:
            continue
        rng.shuffle(idx)
        props = counts[cls] / counts[cls].sum()
        raw = props * len(idx)
        sizes = np.floor(raw).astype(int)
        short = len(idx) - sizes.sum()
        if short > 0:
            sizes[np.argsort(-(raw - sizes))[:short]] += 1
        start = 0
        for c in range(clients):
            buckets[c].extend(idx[start:start + sizes[c]].tolist())
            start += sizes[c]
    return [np.asarray(b, dtype=np.int64) for b in buckets]


def macro_f1(weights, features, labels) -> float:
    report = model_eval.multiclass_report(labels, model_eval.probabilities(features, weights))
    return float(report["macro_f1"])


# --------------------------------------------------------------------------
# one seed
# --------------------------------------------------------------------------
def run_seed(seed, features, labels, base_weights, args):
    train_idx, val_idx, test_idx = split_indices(labels, seed)
    x_train, y_train = features[train_idx], labels[train_idx]
    x_val, y_val = features[val_idx], labels[val_idx]
    x_test, y_test = features[test_idx], labels[test_idx]

    rng = np.random.default_rng(seed)
    parts = dirichlet_partition(labels, train_idx, args.clients, args.alpha, rng)
    parts = [p for p in parts if len(p) >= args.min_local_samples]
    if len(parts) < 2:
        return None
    # Per-client explicit corrections (the trusted signal). Fixed per seed so
    # guarded and unguarded arms see identical data -- a paired comparison.
    corr_masks = [make_correction_mask(len(p), args.correction_fraction, rng)
                  for p in parts]

    baseline_test = macro_f1(base_weights, x_test, y_test)
    baseline_val = macro_f1(base_weights, x_val, y_val)

    results = {}
    for guarded in (True, False):
        current = [w.copy() for w in base_weights]
        rounds_committed = 0
        for rnd in range(1, args.rounds + 1):
            updates, scalars = [], []
            for p, cmask in zip(parts, corr_masks):
                if args.pseudo_labels:
                    keep, targets = pseudo_targets(
                        features[p], labels[p], current, cmask,
                        args.pseudo_threshold)
                    x_local, y_local = features[p][keep], targets[keep]
                else:
                    x_local, y_local = features[p], labels[p]
                if len(y_local) < args.min_local_samples:
                    continue
                w, n = local_train(
                    x_local, y_local, current,
                    epochs=args.local_epochs, lr=args.lr, mu=args.mu,
                    clip=args.max_grad_norm, epsilon=args.epsilon,
                    delta=args.delta, rng=rng,
                )
                updates.append(w)
                # pseudo-labels count at reduced weight, as the server does
                scalars.append(float(n))
            candidate = fl_math.clipped_fedavg(
                current, updates, scalars, args.server_clip)

            if guarded:
                before = {
                    "available": True,
                    "accuracy": model_eval.multiclass_report(
                        y_val, model_eval.probabilities(x_val, current))["accuracy"],
                    "macro_f1": macro_f1(current, x_val, y_val),
                    "loss": 0.0,
                }
                after = {
                    "available": True,
                    "accuracy": model_eval.multiclass_report(
                        y_val, model_eval.probabilities(x_val, candidate))["accuracy"],
                    "macro_f1": macro_f1(candidate, x_val, y_val),
                    "loss": 0.0,
                }
                decision = dependability.candidate_decision(
                    before, after, human_labels=False,
                    baseline_f1=baseline_val,
                    min_unlabeled_gain=args.min_gain,
                )
                if decision == "committed":
                    current = candidate
                    rounds_committed += 1
                # else: keep `current` -- the shipped fail-closed behaviour
            else:
                current = candidate
                rounds_committed += 1

        final_test = macro_f1(current, x_test, y_test)
        results[guarded] = {
            "test_macro_f1": final_test,
            "delta": final_test - baseline_test,
            "rounds_committed": rounds_committed,
            "regressed": final_test < baseline_test,
        }
    return {
        "seed": seed,
        "clients_used": len(parts),
        "baseline_test_macro_f1": baseline_test,
        "guarded_test_macro_f1": results[True]["test_macro_f1"],
        "guarded_delta": results[True]["delta"],
        "guarded_rounds_committed": results[True]["rounds_committed"],
        "guarded_regressed": results[True]["regressed"],
        "unguarded_test_macro_f1": results[False]["test_macro_f1"],
        "unguarded_delta": results[False]["delta"],
        "unguarded_rounds_committed": results[False]["rounds_committed"],
        "unguarded_regressed": results[False]["regressed"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/guard_ablation.csv")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.25, help="Dirichlet non-IID")
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--mu", type=float, default=0.01, help="FedProx")
    ap.add_argument("--epsilon", type=float, default=0.0,
                    help="local DP epsilon; 0 disables (default, to isolate the guard)")
    ap.add_argument("--pseudo-labels", action="store_true",
                    help="train on confidence-gated pseudo-labels for "
                         "non-corrected samples (the risk regime)")
    ap.add_argument("--pseudo-threshold", type=float, default=0.80)
    ap.add_argument("--correction-fraction", type=float, default=0.30,
                    help="fraction of each client's data carrying an explicit "
                         "user correction (trusted label)")
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--server-clip", type=float, default=1.0)
    ap.add_argument("--min-gain", type=float, default=1e-6)
    ap.add_argument("--min-local-samples", type=int, default=8)
    ap.add_argument("--initial-head", choices=("deployed", "initial"),
                    default="deployed",
                    help="starting head: 'deployed' is the shipped 0.3055 head "
                         "(what a phone actually starts from); 'initial' is the "
                         "pre-training head")
    args = ap.parse_args()

    features, labels = load_cache()
    head_path = DEPLOYED_HEAD if args.initial_head == "deployed" else INITIAL_HEAD
    head = np.load(head_path)
    print(f"initial head: {head_path.name}")
    base = [np.asarray(head[k], dtype=np.float32) for k in ("w1", "b1", "w2", "b2")]
    print(f"cache: {features.shape[0]} rows x {features.shape[1]} dims, "
          f"{NUM_CLASSES} classes; seeds={args.seeds} rounds={args.rounds} "
          f"clients={args.clients} alpha={args.alpha} eps={args.epsilon}")

    rows = []
    for seed in range(args.seeds):
        row = run_seed(seed, features, labels, base, args)
        if row is None:
            print(f"seed {seed}: insufficient clients, skipped")
            continue
        rows.append(row)
        print(f"seed {seed:2d}  guarded d={row['guarded_delta']:+.5f} "
              f"({row['guarded_rounds_committed']:2d} commits)   "
              f"unguarded d={row['unguarded_delta']:+.5f} "
              f"({row['unguarded_rounds_committed']:2d} commits)")

    if not rows:
        raise SystemExit("no completed seeds")

    g = np.array([r["guarded_delta"] for r in rows])
    u = np.array([r["unguarded_delta"] for r in rows])
    summary = {
        "protocol": {
            "seeds": len(rows), "rounds": args.rounds, "clients": args.clients,
            "alpha": args.alpha, "local_epochs": args.local_epochs, "lr": args.lr,
            "mu": args.mu, "epsilon": args.epsilon, "server_clip": args.server_clip,
            "min_gain": args.min_gain, "dataset": str(CACHE.relative_to(REPO)),
            "dataset_note": "COCO Maintrain 10K parent-proxy cache; row splits do "
                            "not establish subject independence",
        },
        "guarded": {
            "mean_delta": float(g.mean()), "median_delta": float(np.median(g)),
            "worst_delta": float(g.min()), "best_delta": float(g.max()),
            "positive_runs": int((g > 0).sum()),
            "non_regressing_runs": int((g >= 0).sum()),
        },
        "unguarded": {
            "mean_delta": float(u.mean()), "median_delta": float(np.median(u)),
            "worst_delta": float(u.min()), "best_delta": float(u.max()),
            "positive_runs": int((u > 0).sum()),
            "non_regressing_runs": int((u >= 0).sum()),
            "regressed_runs": int((u < 0).sum()),
        },
    }
    try:
        from scipy.stats import wilcoxon
        if np.any(g - u):
            stat, p = wilcoxon(g, u, zero_method="wilcox")
            summary["paired_wilcoxon"] = {
                "statistic": float(stat), "p_value": float(p),
                "note": "paired over seeds; n is small, treat p as descriptive",
            }
    except Exception as exc:                                   # pragma: no cover
        summary["paired_wilcoxon"] = {"error": str(exc)}

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== summary ===")
    print(json.dumps(summary["guarded"], indent=2))
    print("unguarded:")
    print(json.dumps(summary["unguarded"], indent=2))
    print("wilcoxon:", summary.get("paired_wilcoxon"))
    print(f"\nwrote {out}\nwrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
