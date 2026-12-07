#!/usr/bin/env python3
"""Compile and execute production Kotlin math, codec and sync control on a JVM.

Requires a local Kotlin compiler/JDK. Uses real cached backbone features and,
when available, the public-image smoke features. This is not an Android build.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import zlib

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from experiments.head_pipeline import ROOT, sha256
sys.path.insert(0, str(ROOT / "server"))
from model_eval import atomic_write_json, probabilities
from model_manager import LAYER_SCHEMA, ModelManager
from dependability import verify_integrity
from experiments.privacy_reference import gaussian_sigma


def run(kotlinc: str, output: Path):
    directory = ROOT / ".cache/kotlin-check"
    directory.mkdir(parents=True, exist_ok=True)
    model = ROOT / "server/models/head_weights.npz"
    with np.load(model, allow_pickle=False) as data:
        weights = [data[name].copy() for name, _ in LAYER_SCHEMA]
    raw = b"".join(struct.pack("<I", value.size * 4) + value.astype("<f4").tobytes() for value in weights)
    (directory / "head.txt").write_text(base64.b64encode(zlib.compress(raw)).decode())
    with np.load(ROOT / "server/models/validation_features.npz", allow_pickle=False) as cache:
        indices = np.concatenate([np.flatnonzero(cache["labels"] == c)[:2] for c in range(7)])
        features, labels = cache["features"][indices].copy(), cache["labels"][indices].copy()
    smoke = ROOT / ".cache/backbone_smoke.npz"
    if smoke.exists():
        with np.load(smoke, allow_pickle=False) as data:
            features = np.concatenate([features, data["legacy"]])
            labels = np.concatenate([labels, np.full(len(data["legacy"]), -1)])
    feature_bytes = struct.pack("<I", len(features)) + b"".join(struct.pack("<i", int(y)) + x.astype("<f4").tobytes() for x, y in zip(features, labels))
    (directory / "features.bin").write_bytes(feature_bytes)
    sources = ROOT / "android/app/src/main/java/com/fgt/galleryfl/data"
    files = [sources / name for name in ("ml/ClassificationHead.kt", "ml/ClassificationPolicy.kt", "ml/DPNoiseInjector.kt", "ml/LocalTrainer.kt", "network/WeightSerializer.kt", "network/ModelReconciler.kt", "taxonomy/TaxonomyConfig.kt", "taxonomy/TaxonomyFolderPolicy.kt")]
    command = [kotlinc, *map(str, files), str(ROOT / "tests/kotlin/CoreChecks.kt"), str(ROOT / "tests/kotlin/SyncChecks.kt"), "-include-runtime", "-d", str(directory / "checks.jar")]
    subprocess.run(command, check=True, cwd=ROOT)
    compiler_lib = Path(kotlinc).resolve().parents[1] / "lib/kotlin-compiler.jar"
    syntax_jar = directory / "syntax.jar"
    subprocess.run([kotlinc, str(ROOT / "tests/kotlin/SyntaxCheck.kt"), "-cp", str(compiler_lib),
                    "-include-runtime", "-d", str(syntax_jar)], check=True, cwd=ROOT)
    java = str(Path(os.environ["JAVA_HOME"]) / "bin/java") if "JAVA_HOME" in os.environ else shutil.which("java")
    if not java:
        raise RuntimeError("Set JAVA_HOME to a JDK")
    syntax = subprocess.check_output([java, "-cp", str(syntax_jar) + os.pathsep + str(compiler_lib),
                                      "SyntaxCheckKt", str(ROOT / "android")], text=True)
    synchronization = subprocess.check_output([java, "-cp", str(directory / "checks.jar"), "SyncChecks"], text=True, cwd=ROOT).splitlines()
    subprocess.run([java, "-cp", str(directory / "checks.jar"), "CoreChecksKt", str(directory / "head.txt"), str(directory / "features.bin"),
                    str(directory / "output.json"), str(directory / "updated_head.txt")], check=True, cwd=ROOT)
    kotlin = json.loads((directory / "output.json").read_text())
    # Exercise the reverse wire direction with the production Python decoder,
    # not only a Kotlin-to-Kotlin round trip or inference comparison.
    decoded_update = ModelManager(str(model.parent)).deserialize_weights((directory / "updated_head.txt").read_text())
    valid, reason, _ = verify_integrity(decoded_update, weights)
    if not valid:
        raise AssertionError(f"Python rejected the real Kotlin training payload: {reason}")
    kotlin["python_decoded_kotlin_update_integrity"] = True
    reference = probabilities(features, weights)
    measured = np.asarray(kotlin.pop("predictions"))
    error = float(np.max(np.abs(reference - measured)))
    decisions_equal = int(np.sum(reference.argmax(axis=1) == measured.argmax(axis=1)))
    sigma_expected = gaussian_sigma(3, 1e-5, 1, 100, 3)
    if not np.isclose(kotlin["sigma_epsilon3_delta1e5_clip1_n100_steps3"], sigma_expected, rtol=1e-6):
        raise AssertionError("Kotlin/Python privacy calibration differs")
    gates = json.loads((ROOT / "server/models/thresholds.json").read_text())["confidence_thresholds"]
    from model_eval import LABELS
    selected = []
    for prob in reference:
        top = int(prob.argmax())
        selected.append(top if prob[top] >= gates[LABELS[top]] and prob[top] - np.sort(prob)[-2] >= .1 else None)
    policy_agrees = selected == kotlin["selected_classes"] and tuple(kotlin["labels"]) == LABELS
    passed = error <= 1e-4 and decisions_equal == len(features) and policy_agrees
    # Report the measured parity instead of silently loosening a tolerance.
    report = {"command": [sys.executable, "-m", "scripts.check_kotlin_core", "--kotlinc", str(kotlinc), "--output", str(output)],
              "purpose": "Production Kotlin/JVM math and codec on real backbone features, plus deterministic synchronization control; not an Android build or phone acceptance",
              "passed": passed, "probability_tolerance": 1e-4, "selective_policy_agrees": policy_agrees,
              "kotlin_syntax": syntax.strip(), "synchronization_checks": synchronization,
              "kotlin_compiler": subprocess.check_output([kotlinc, "-version"], stderr=subprocess.STDOUT, text=True).strip(),
              "num_feature_rows": len(features), "cached_labeled_rows": int(np.sum(labels >= 0)),
              "fresh_public_image_rows": int(np.sum(labels < 0)),
              "head_sha256": sha256(model), "python_kotlin_max_probability_difference": error,
              "python_kotlin_argmax_agreements": decisions_equal, "checks": kotlin,
              "limitations": ["No Android SDK/Compose build or device execution", "Legacy head is ill-conditioned; inference numerical parity must be measured", "This test does not establish a DP guarantee or an accuracy gain"]}
    atomic_write_json(output, report)
    print(json.dumps(report, indent=2))
    if not passed:
        raise AssertionError("Kotlin/NumPy head or policy parity exceeded the declared tolerance")
    return error, decisions_equal, len(features)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kotlinc", default=shutil.which("kotlinc"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.kotlinc:
        parser.error("Pass --kotlinc and set JAVA_HOME. No fake Android stubs are used.")
    run(args.kotlinc, args.output)
