#!/usr/bin/env python3
"""Pinned public-image smoke check, not an accuracy benchmark.

--download uses GitHub's content API through gh; private photos are never sent.
No raw-RGB feature is fed to the legacy head.
"""
import argparse
import base64
import importlib.metadata
import json
from pathlib import Path
import subprocess

import numpy as np
from experiments.head_pipeline import BACKBONE_SHA256, Backbone, LEGACY, RAW_RGB, RESIZE_PROFILE, ROOT, sha256, safe_output
from model_eval import LABELS, atomic_write_json, probabilities


def run(image_dir: Path, feature_path: Path, download: bool):
    fixtures = json.loads((ROOT / "tests/fixtures/smoke_images.json").read_text())
    image_dir.mkdir(parents=True, exist_ok=True)
    for image in fixtures["images"]:
        path = image_dir / image["file"]
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing {path}. Pass --download to retrieve the pinned public fixture")
            content = subprocess.check_output(["gh", "api", f"repos/{image['repository']}/contents/{image['path']}?ref={image['revision']}", "--jq", ".content"])
            path.write_bytes(base64.b64decode(content))
        if sha256(path) != image["sha256"]:
            raise ValueError(f"Image checksum mismatch: {path}")
    backbone = Backbone()
    profiles = {}
    repeated_max_error = 0.0
    for profile in (LEGACY, RAW_RGB):
        values = []
        for row in fixtures["images"]:
            path = image_dir / row["file"]
            feature = backbone.extract(path, profile)
            repeated_max_error = max(repeated_max_error, float(np.max(np.abs(feature - backbone.extract(path, profile)))))
            values.append(feature)
        profiles[profile] = np.stack(values)
    if repeated_max_error > 1e-6:
        raise ValueError("Backbone inference is not repeatable within 1e-6")
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(feature_path, legacy=profiles[LEGACY], raw_rgb=profiles[RAW_RGB],
                        image_sha256=np.asarray([r["sha256"] for r in fixtures["images"]]),
                        backbone_sha256=np.asarray(BACKBONE_SHA256))
    with np.load(ROOT / "server/models/head_weights.npz", allow_pickle=False) as head:
        probs = probabilities(profiles[LEGACY], [head[k] for k in ("w1", "b1", "w2", "b2")])
    return {
        "command": "OPENBLAS_NUM_THREADS=1 python -m scripts.smoke_backbone --download --output results/backbone_smoke.json --features .cache/backbone_smoke.npz",
        "purpose": fixtures["purpose"], "num_images": len(fixtures["images"]),
        "backbone_sha256": BACKBONE_SHA256, "runtime": "ai-edge-litert",
        "runtime_version": importlib.metadata.version("ai-edge-litert"),
        "pillow_version": importlib.metadata.version("Pillow"), "resize_profile": RESIZE_PROFILE,
        "projection_shape": list(profiles[LEGACY].shape), "repeated_inference_max_abs_error": repeated_max_error,
        "profile_mean_feature_std_across_images": {key: float(values.std(axis=0).mean()) for key, values in profiles.items()},
        "legacy_head_predictions_not_ground_truth": [
            {"image": row["file"], "image_sha256": row["sha256"],
             "argmax": LABELS[int(prob.argmax())], "score": float(prob.max())}
            for row, prob in zip(fixtures["images"], probs)],
        "raw_rgb_head_evaluated": False,
        "limitations": ["Eight convenience fixtures do not cover seven gallery parents", "No accuracy/FL improvement is inferred from this smoke check", "Pillow/CPU inference is not an Android device test", "Raw-RGB features require a newly trained matching head; the old head is deliberately NOT evaluated on them"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--image-dir", type=Path, default=ROOT / ".cache/smoke-images")
    parser.add_argument("--features", type=Path, default=ROOT / ".cache/backbone_smoke.npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.features, args.output):
        safe_output(path)
    report = run(args.image_dir, args.features, args.download)
    atomic_write_json(args.output, report)
    print(json.dumps({"images": report["num_images"], "repeat_max_error": report["repeated_inference_max_abs_error"],
                      "profile_mean_feature_std_across_images": report["profile_mean_feature_std_across_images"]}, indent=2))
