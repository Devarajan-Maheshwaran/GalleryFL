#!/usr/bin/env python3
"""Re-extract real images with the SHIPPED TFLite and fit a compatible head.

No downloads, random-backbone fallback or automatic deployment. All output is a
research candidate; a raw-RGB head must never be paired with a legacy client.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

# Set before NumPy import for predictable, modest CPU/memory usage.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from model_eval import LABELS, atomic_write_json, evaluate, multiclass_report, probabilities

BACKBONE = ROOT / "server/models/base_model.tflite"
BACKBONE_SHA256 = "24d30971cb279c7aeaf5700dafc8c3aa558a172a4fcd8436149f033a24687e50"
LEGACY = "legacy_double_normalization_v1"
RAW_RGB = "embedded_raw_rgb_v2"
RESIZE_PROFILE = "Pillow EXIF transpose, RGB, bilinear stretch 224x224; not bit-identical to Android ImageDecoder"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Backbone:
    def __init__(self, path: Path = BACKBONE):
        if sha256(path) != BACKBONE_SHA256:
            raise ValueError("Backbone differs from the audited, shipped TFLite; no replacement is allowed")
        # tflite-runtime 2.14 fails on this graph's FULLY_CONNECTED v12 op.
        from ai_edge_litert.interpreter import Interpreter
        self.runtime = Interpreter(model_path=str(path), num_threads=1)
        self.runtime.allocate_tensors()
        self.input = self.runtime.get_input_details()[0]
        if tuple(self.input["shape"]) != (1, 224, 224, 3) or self.input["dtype"] != np.float32:
            raise ValueError("Unexpected backbone input")
        self.output = next(d for d in self.runtime.get_output_details() if tuple(d["shape"]) == (1, 1024))

    def extract(self, path: Path, profile: str) -> np.ndarray:
        if profile not in (LEGACY, RAW_RGB):
            raise ValueError("Explicit preprocessing profile required")
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            values = np.asarray(rgb, dtype=np.float32)
        if profile == LEGACY:
            values = values / np.float32(127.5) - np.float32(1)
        # The unchanged graph itself performs x * (1/127.5) - 1.
        self.runtime.set_tensor(self.input["index"], values[None])
        self.runtime.invoke()
        feature = self.runtime.get_tensor(self.output["index"])[0].copy()
        if not np.isfinite(feature).all():
            raise ValueError(f"Non-finite backbone output for {path.name}")
        return feature


def read_manifest(path: Path) -> tuple[list[dict], list[Path]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest must be a non-empty JSON array")
    paths, hashes, group_splits = [], set(), {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every manifest row must be a JSON object")
        for key in ("path", "label", "split", "group", "source", "license", "sha256"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Every image needs a non-empty {key}")
        if row["label"] not in LABELS or row["split"] not in ("train", "val", "test"):
            raise ValueError("Unknown label or split")
        image = (path.parent / row["path"]).resolve()
        digest = sha256(image)
        if digest != row["sha256"]:
            raise ValueError(f"Image checksum mismatch: {row['path']}")
        if digest in hashes:
            raise ValueError("Duplicate image bytes (including cross-split copies) are forbidden")
        hashes.add(digest)
        previous = group_splits.setdefault(row["group"], row["split"])
        if previous != row["split"]:
            raise ValueError("A person/event/burst group crosses train/val/test")
        paths.append(image)
    return rows, paths


def extract_manifest(manifest: Path, output: Path, profile: str) -> None:
    safe_output(output)
    rows, paths = read_manifest(manifest)
    backbone = Backbone()
    features = np.stack([backbone.extract(path, profile) for path in paths])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, features=features,
        labels=np.asarray([LABELS.index(row["label"]) for row in rows]),
        splits=np.asarray([row["split"] for row in rows]),
        groups=np.asarray([row["group"] for row in rows]),
        image_sha256=np.asarray([row["sha256"] for row in rows]),
        label_names=np.asarray(LABELS), backbone_sha256=np.asarray(BACKBONE_SHA256),
        input_preprocessing=np.asarray(profile), manifest_sha256=np.asarray(sha256(manifest)),
        resize_profile=np.asarray(RESIZE_PROFILE),
        litert_version=np.asarray(importlib.metadata.version("ai-edge-litert")),
        pillow_version=np.asarray(importlib.metadata.version("Pillow")))
    atomic_write_json(output.with_suffix(".provenance.json"), {
        "manifest_sha256": sha256(manifest), "input_preprocessing": profile,
        "backbone_sha256": BACKBONE_SHA256, "resize_profile": RESIZE_PROFILE,
        "images": rows,
    })


def fold_normalization(weights, mean, scale):
    w1, b1, w2, b2 = weights
    return [(w1 / scale[:, None]).astype(np.float32),
            (b1 - (mean / scale) @ w1).astype(np.float32), w2.copy(), b2.copy()]


def forward_with_hidden(x, weights):
    w1, b1, w2, b2 = weights
    hidden = np.maximum(x @ w1 + b1, 0)
    logits = hidden @ w2 + b2
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return hidden, exp / exp.sum(axis=1, keepdims=True)


def loss_gradients(x, y, weights, quality=None):
    """Categorical CE, all head layers. Backbone never participates in training."""
    hidden, probs = forward_with_hidden(x, weights)
    quality = np.ones(len(y), dtype=np.float32) if quality is None else quality
    loss = float(np.mean(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-8, 1)) * quality))
    dlogits = probs.copy()
    dlogits[np.arange(len(y)), y] -= 1
    dlogits *= quality[:, None] / len(y)
    dhidden = (dlogits @ weights[2].T) * (hidden > 0)
    return loss, [x.T @ dhidden, dhidden.sum(axis=0), hidden.T @ dlogits, dlogits.sum(axis=0)]


def fit_head(x_train, y_train, x_val, y_val, *, epochs=80, lr=0.003, seed=0):
    rng = np.random.default_rng(seed)
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale = np.where(scale < 1e-5, 1, scale).astype(np.float32)
    x = ((x_train - mean) / scale).astype(np.float32)
    v = ((x_val - mean) / scale).astype(np.float32)
    weights = [rng.normal(0, np.sqrt(2 / 1024), (1024, 256)).astype(np.float32), np.zeros(256, np.float32),
               rng.normal(0, 0.01, (256, 7)).astype(np.float32), np.zeros(7, np.float32)]
    m, variance = [np.zeros_like(w) for w in weights], [np.zeros_like(w) for w in weights]
    counts = np.bincount(y_train, minlength=7)
    quality = np.asarray([len(y_train) / (7 * max(counts[y], 1)) for y in y_train], np.float32)
    history, best, best_key = [], None, (-1.0, -float("inf"))
    for epoch in range(1, epochs + 1):
        loss, gradients = loss_gradients(x, y_train, weights, quality)
        for i, gradient in enumerate(gradients):
            m[i] = 0.9 * m[i] + 0.1 * gradient
            variance[i] = 0.999 * variance[i] + 0.001 * gradient ** 2
            weights[i] -= lr * (m[i] / (1 - 0.9 ** epoch)) / (np.sqrt(variance[i] / (1 - 0.999 ** epoch)) + 1e-8)
        _, val_probs = forward_with_hidden(v, weights)
        validation = multiclass_report(y_val, val_probs)
        history.append({"epoch": epoch, "train_loss": loss, "val_macro_f1": validation["macro_f1"], "val_loss": validation["loss"]})
        key = (validation["macro_f1"], -validation["loss"])
        if key > best_key:
            best, best_key = [w.copy() for w in weights], key
    return fold_normalization(best, mean, scale), history


def selective_report(y, probs, thresholds, margin=0.10):
    top = probs.argmax(axis=1)
    runner_up = np.sort(probs, axis=1)[:, -2]
    selected = ((probs[np.arange(len(y)), top] >= np.asarray(thresholds)[top]) &
                (probs[np.arange(len(y)), top] - runner_up >= margin))
    correct = int(np.sum((top == y) & selected))
    count = int(selected.sum())
    return {"assigned": count, "unclassified": int(len(y) - count), "coverage": count / len(y),
            "correct_assigned": correct, "selective_accuracy": correct / count if count else None,
            "correct_assigned_over_all": correct / len(y),
            "thresholds": dict(zip(LABELS, map(float, thresholds))), "minimum_top2_margin": margin}


def calibrate_thresholds(y, probs, target_precision=0.90, min_assigned=30):
    """Validation-only conservative Wilson lower-bound gates; no test tuning.

    This is a heuristic on the supplied validation distribution, not a guarantee
    under domain shift. Insufficient evidence disables automatic assignment.
    """
    gates = np.full(7, 1.01, dtype=np.float64)
    top = probs.argmax(axis=1)
    margin = probs.max(axis=1) - np.sort(probs, axis=1)[:, -2]
    for c in range(7):
        for threshold in np.linspace(0.50, 0.99, 50):
            selected = (top == c) & (probs[:, c] >= threshold) & (margin >= 0.10)
            n = int(selected.sum())
            if n < min_assigned:
                continue
            p = float(np.mean(y[selected] == c))
            z = 1.96
            lower = (p + z*z/(2*n) - z*np.sqrt((p*(1-p) + z*z/(4*n))/n)) / (1 + z*z/n)
            if lower >= target_precision:
                gates[c] = threshold
                break
    return gates


def train_candidate(cache_path: Path, output: Path, *, epochs: int, lr: float, seed: int):
    safe_output(output)
    if not (epochs > 0 and np.isfinite(lr) and lr > 0):
        raise ValueError("epochs and lr must be positive and finite")
    with np.load(cache_path, allow_pickle=False) as cache:
        required = {"features", "labels", "splits", "groups", "image_sha256", "label_names", "backbone_sha256", "input_preprocessing", "manifest_sha256"}
        if not required.issubset(cache.files):
            raise ValueError("Cache lacks raw-image provenance/splits. Re-extract images; the legacy cache is not retraining evidence")
        x, y, splits = cache["features"].copy(), cache["labels"].copy(), cache["splits"].copy()
        profile = str(cache["input_preprocessing"].item())
        if (str(cache["backbone_sha256"].item()) != BACKBONE_SHA256 or tuple(cache["label_names"]) != LABELS
                or profile not in (LEGACY, RAW_RGB)):
            raise ValueError("Cache/head contract mismatch")
        if (y.ndim != 1 or not np.issubdtype(y.dtype, np.integer) or x.shape != (len(y), 1024)
                or not np.isfinite(x).all() or np.any((y < 0) | (y >= 7))):
            raise ValueError("Invalid features or labels")
        groups, image_hashes = cache["groups"].copy(), cache["image_sha256"].copy()
        if any(values.shape != (len(y),) for values in (splits, groups, image_hashes)):
            raise ValueError("Each feature needs one split, group and image hash")
        if any(not str(group).strip() for group in groups):
            raise ValueError("Every image needs a group")
        if len(np.unique(image_hashes)) != len(y):
            raise ValueError("Duplicate images in cache")
        for group in np.unique(groups):
            if len(set(splits[groups == group])) != 1:
                raise ValueError("Cross-split group leakage")
        manifest_hash = str(cache["manifest_sha256"].item())
    for split in ("train", "val", "test"):
        counts = np.bincount(y[splits == split], minlength=7)
        independent_groups = [len(set(groups[(splits == split) & (y == c)])) for c in range(7)]
        if np.any(counts < 2) or min(independent_groups) < 2:
            raise ValueError(f"Need at least two independently grouped real images per parent in {split}; missing coverage is not silently synthesized")
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("Unexpected split")
    train, val, test = [splits == key for key in ("train", "val", "test")]
    weights, history = fit_head(x[train], y[train], x[val], y[val], epochs=epochs, lr=lr, seed=seed)
    # Temperature selected on validation NLL only, then folded into w2/b2.
    candidates = []
    for temperature in np.geomspace(0.5, 5.0, 41):
        trial = [weights[0], weights[1], weights[2] / temperature, weights[3] / temperature]
        candidates.append((evaluate(x[val], y[val], trial)["loss"], float(temperature)))
    temperature = min(candidates)[1]
    weights[2] /= temperature
    weights[3] /= temperature
    val_probs = probabilities(x[val], weights)
    thresholds = calibrate_thresholds(y[val], val_probs)
    # Test is read only after fitting, early selection and calibration are done.
    test_probs = probabilities(x[test], weights)
    validation = write_candidate_bundle(output, weights, x[val], y[val], profile, thresholds)
    atomic_write_json(output / "training_report.json", {
        "seed": seed, "epochs": epochs, "learning_rate": lr, "temperature": temperature,
        "backbone_sha256": BACKBONE_SHA256, "feature_cache_sha256": sha256(cache_path),
        "manifest_sha256": manifest_hash, "input_preprocessing": profile, "history": history,
        "validation": validation,
        "test": multiclass_report(y[test], test_probs),
        "test_selective": selective_report(y[test], test_probs, thresholds),
        "limitations": ["No phone/Windows performance claim", "Minimum class coverage is not statistical adequacy", "Near-duplicates/person/event leakage require truthful manual group IDs", "Candidate is not automatically installed; raw-RGB preprocessing is incompatible with the shipped Android profile"],
    })


def write_candidate_bundle(output: Path, weights, validation_features, validation_labels, profile: str, thresholds):
    """Write a review-only runtime bundle. No test rows are supplied or exported."""
    safe_output(output)
    if profile not in (LEGACY, RAW_RGB) or sha256(BACKBONE) != BACKBONE_SHA256:
        raise ValueError("Candidate backbone/preprocessing contract mismatch")
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if thresholds.shape != (7,) or not np.isfinite(thresholds).all() or np.any(thresholds < 0):
        raise ValueError("Invalid class gates")
    validation = evaluate(validation_features, validation_labels, weights)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "head_weights.npz", **dict(zip(("w1", "b1", "w2", "b2"), weights)), model_version=np.asarray(1))
    schema = json.loads((ROOT / "server/models/model_schema.json").read_text())
    schema.update(input_preprocessing=profile, artifact_purpose="research_candidate_not_auto_deployed",
                  preprocessing_note="Fresh manifest-derived features and a matching retrained head. The raw-RGB profile is NOT compatible with the shipped legacy Android preprocessing.")
    atomic_write_json(output / "model_schema.json", schema)
    atomic_write_json(output / "thresholds.json", {"confidence_thresholds": dict(zip(LABELS, thresholds.tolist())), "minimum_top2_margin": 0.10,
                                               "note": "Validation-only Wilson precision gates; no domain-shift guarantee"})
    atomic_write_json(output / "baseline_metrics.json", validation | {
        "backbone_sha256": BACKBONE_SHA256, "input_preprocessing": profile,
        "labels": list(LABELS), "dataset_note": "Candidate validation rows; repeatedly used for selection, NOT untouched test", "model_version": 1,
    })
    np.savez_compressed(output / "validation_features.npz", features=validation_features, labels=validation_labels,
                        label_names=np.asarray(LABELS), backbone_sha256=np.asarray(BACKBONE_SHA256),
                        input_preprocessing=np.asarray(profile))
    import shutil
    shutil.copy2(BACKBONE, output / "base_model.tflite")
    (output / "model_version.txt").write_text("1\n", encoding="utf-8")
    return validation


def safe_output(path: Path):
    target = path.resolve()
    for protected in (ROOT / "server/models", ROOT / "android"):
        if target == protected or protected in target.parents:
            raise ValueError("Research tools never overwrite shipped Android/server artifacts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract")
    extract.add_argument("--manifest", type=Path, required=True)
    extract.add_argument("--output", type=Path, required=True)
    extract.add_argument("--profile", choices=(LEGACY, RAW_RGB), required=True)
    train = commands.add_parser("train")
    train.add_argument("--features", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=80)
    train.add_argument("--lr", type=float, default=0.003)
    train.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    safe_output(args.output)
    if args.command == "extract":
        extract_manifest(args.manifest, args.output, args.profile)
    else:
        if not (args.epochs > 0 and np.isfinite(args.lr) and args.lr > 0):
            parser.error("epochs and lr must be positive and finite")
        train_candidate(args.features, args.output, epochs=args.epochs, lr=args.lr, seed=args.seed)
    print(f"Wrote {args.output}. Shipped model files are unchanged.")


if __name__ == "__main__":
    main()
