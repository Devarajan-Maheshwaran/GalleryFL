#!/usr/bin/env python3
"""Recompute artifact and selective metrics; never imports/runs the server."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from experiments.head_pipeline import BACKBONE, BACKBONE_SHA256, LEGACY, ROOT, sha256, selective_report
sys.path.insert(0, str(ROOT / "server"))
from model_eval import LABELS, atomic_write_json, multiclass_report, probabilities


def verify():
    android = ROOT / "android/app/src/main/assets/models/base_model.tflite"
    if sha256(android) != sha256(BACKBONE) or sha256(BACKBONE) != BACKBONE_SHA256:
        raise ValueError("Android/server backbone bytes differ from the pinned artifact")
    directory = BACKBONE.parent
    schema = json.loads((directory / "model_schema.json").read_text())
    if tuple(schema["labels"]) != LABELS or schema["input_preprocessing"] != LEGACY:
        raise ValueError("Shipped model/profile contract changed")
    with np.load(directory / "validation_features.npz", allow_pickle=False) as cache:
        if str(cache["backbone_sha256"].item()) != BACKBONE_SHA256 or tuple(cache["label_names"]) != LABELS:
            raise ValueError("Legacy feature cache has a different backbone/label order")
        features, labels = cache["features"], cache["labels"]
    heads = {}
    gates = json.loads((directory / "thresholds.json").read_text())["confidence_thresholds"]
    for name in ("head_weights.npz", "initial_head_weights.npz"):
        with np.load(directory / name, allow_pickle=False) as head:
            weights = [head[key] for key in ("w1", "b1", "w2", "b2")]
        probs = probabilities(features, weights)
        heads[name] = {"sha256": sha256(directory / name), "argmax": multiclass_report(labels, probs),
                       "selective": selective_report(labels, probs, [gates[label] for label in LABELS])}
    return {"producer": "experiments.verify_model.verify",
            "backbone_sha256": BACKBONE_SHA256, "android_server_backbone_identical": True,
            "cache_sha256": sha256(directory / "validation_features.npz"),
            "input_preprocessing": LEGACY, "heads": heads,
            "environment": {"python": platform.python_version(), "numpy": np.__version__},
            "limitations": ["Legacy cache has no raw-image manifest/export provenance", "Historical preprocessing is assumed for compatibility; raw images are needed to verify/regenerate it", "Cache is reused for model selection, not an untouched test set", "Proxy labels and source-training overlap cannot be independently established from this repository", "Not measured phone accuracy, performance or a new accuracy gain", "Fixed class thresholds/margin are heuristics, not calibrated guarantees"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = verify()
    report["command"] = [sys.executable, "-m", "experiments.verify_model", *sys.argv[1:]]
    atomic_write_json(args.output, report)
    print(json.dumps({key: {"accuracy": value["argmax"]["accuracy"], "macro_f1": value["argmax"]["macro_f1"],
                             "selective": value["selective"]} for key, value in report["heads"].items()}, indent=2))
