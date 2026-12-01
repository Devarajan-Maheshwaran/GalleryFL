import base64
import hashlib
import json
import logging
import os
import struct
import tempfile
import zlib
from pathlib import Path
from typing import List, Tuple

import numpy as np

from taxonomy_parser import TaxonomyParser, get_model_schema
from runtime import DATA_DIR, SERVER_DIR

BASE_DIR = SERVER_DIR
RUNTIME_DATA_DIR = DATA_DIR
try:
    taxonomy = TaxonomyParser(BASE_DIR / "taxonomy.json")
    CLASS_LABELS = taxonomy.model_labels
    NUM_CLASSES = taxonomy.num_classes
except Exception as exc:
    raise RuntimeError(f"Failed to load taxonomy.json: {exc}") from exc

LAYER_SCHEMA: List[Tuple[str, Tuple[int, ...]]] = get_model_schema(NUM_CLASSES)


class ModelManager:
    """Own the strict four-tensor, seven-parent FL head contract."""

    def __init__(self, model_dir: str = "models"):
        model_path = Path(model_dir)
        if not model_path.is_absolute() and model_dir == "models":
            configured = os.environ.get("FGT_MODEL_DIR")
            model_path = Path(configured).expanduser() if configured else RUNTIME_DATA_DIR / "models"
        self.model_dir = str(model_path.resolve())
        os.makedirs(self.model_dir, exist_ok=True)
        self.global_weights: List[np.ndarray] = []
        self.current_version: int = 0
        self._validate_schema_file()
        self._load_or_initialize()
        self._print_startup_metadata()

    def _print_startup_metadata(self) -> None:
        logging.info("=== ModelManager Startup Metadata ===")
        logging.info("Model Version: %s", self.current_version)
        logging.info("NUM_CLASSES: %s", NUM_CLASSES)
        logging.info("Class labels: %s", CLASS_LABELS)
        logging.info("Layer Order: %s", [name for name, _ in LAYER_SCHEMA])
        logging.info("Layer Shapes: %s", [shape for _, shape in LAYER_SCHEMA])
        logging.info("=====================================")

    def _validate_schema_file(self) -> None:
        schema_path = Path(self.model_dir) / "model_schema.json"
        if not schema_path.is_file():
            raise RuntimeError(f"Schema file not found at {schema_path}")
        with schema_path.open("r", encoding="utf-8") as handle:
            schema_data = json.load(handle)
        if int(schema_data.get("num_classes", -1)) != NUM_CLASSES:
            raise RuntimeError(
                f"Schema num_classes mismatch: expected {NUM_CLASSES}, "
                f"got {schema_data.get('num_classes')}"
            )
        self.input_preprocessing = schema_data.get("input_preprocessing", "legacy_double_normalization_v1")
        if self.input_preprocessing not in {"legacy_double_normalization_v1", "embedded_raw_rgb_v2"}:
            raise RuntimeError("Unsupported input preprocessing profile")
        self.backbone_sha256 = hashlib.sha256((Path(self.model_dir) / "base_model.tflite").read_bytes()).hexdigest()
        expected_hash = schema_data.get("backbone_sha256")
        if expected_hash and expected_hash != self.backbone_sha256:
            raise RuntimeError("Backbone checksum differs from the head schema")
        labels = schema_data.get("labels")
        if labels is not None and labels != CLASS_LABELS:
            raise RuntimeError(f"Schema labels mismatch: expected {CLASS_LABELS}, got {labels}")
        json_layers = schema_data.get("layers", [])
        if len(json_layers) != len(LAYER_SCHEMA):
            raise RuntimeError(
                f"Schema layer count mismatch: expected {len(LAYER_SCHEMA)}, got {len(json_layers)}"
            )
        for (name, shape), json_layer in zip(LAYER_SCHEMA, json_layers):
            if json_layer.get("name") != name or tuple(json_layer.get("shape", [])) != shape:
                raise RuntimeError(
                    f"Schema mismatch for {name}: expected {shape}, got {json_layer}"
                )

    def _load_or_initialize(self) -> None:
        active_snapshot = Path(self.model_dir) / "head_weights.npz"
        initial_snapshot = Path(self.model_dir) / "initial_head_weights.npz"
        target_snapshot = active_snapshot if active_snapshot.exists() else initial_snapshot
        if not target_snapshot.exists():
            raise RuntimeError(
                f"Neither {active_snapshot} nor {initial_snapshot} exists"
            )

        try:
            with np.load(target_snapshot, allow_pickle=False) as data:
                weights: List[np.ndarray] = []
                for name, expected_shape in LAYER_SCHEMA:
                    if name not in data:
                        raise ValueError(f"Missing key {name!r}")
                    value = np.asarray(data[name], dtype=np.float32)
                    if value.shape != expected_shape:
                        raise ValueError(
                            f"Shape mismatch for {name}: expected {expected_shape}, got {value.shape}. "
                            "Install a valid seven-parent production head."
                        )
                    if not np.all(np.isfinite(value)):
                        raise ValueError(f"Non-finite values in {name}")
                    weights.append(value)
                saved_version = int(data["model_version"]) if "model_version" in data else None
            self.global_weights = weights
            version_path = Path(self.model_dir) / "model_version.txt"
            if saved_version is not None:
                if saved_version < 1:
                    raise ValueError("Invalid checkpoint version")
                self.current_version = saved_version
            elif target_snapshot == active_snapshot and version_path.exists():
                self.current_version = int(version_path.read_text(encoding="utf-8").strip())
            else:
                self.current_version = 1
            if not 1 <= self.current_version <= 2147483647:
                raise ValueError("Model version is outside the Android integer contract")
            logging.info("Loaded model weights v%s from %s", self.current_version, target_snapshot)
        except Exception as exc:
            raise RuntimeError(f"Failed to load saved weights from {target_snapshot}: {exc}") from exc

    def _save_snapshot(self, weights, version: int) -> None:
        """The NPZ is the atomic commit record: tensors AND version together.

        model_version.txt remains a best-effort legacy mirror, not the source
        of truth after the first new-format commit.
        """
        snapshot_path = Path(self.model_dir) / "head_weights.npz"
        payload = {name: weight for (name, _), weight in zip(LAYER_SCHEMA, weights)}
        payload["model_version"] = np.asarray(version, dtype=np.int64)
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.model_dir, suffix=".npz", delete=False) as handle:
                temp_name = handle.name
                np.savez_compressed(handle, **payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, snapshot_path)
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)
        try:
            (Path(self.model_dir) / "model_version.txt").write_text(f"{version}\n", encoding="utf-8")
        except OSError:
            logging.warning("Legacy version mirror could not be written; NPZ commit is authoritative")

    def get_serialized_weights(self) -> str:
        byte_chunks = []
        for weight, (_, shape) in zip(self.global_weights, LAYER_SCHEMA):
            layer_bytes = weight.reshape(shape).astype("<f4", copy=False).tobytes()
            byte_chunks.append(struct.pack("<I", len(layer_bytes)) + layer_bytes)
        compressed = zlib.compress(b"".join(byte_chunks), level=6)
        return base64.b64encode(compressed).decode("ascii")

    def deserialize_weights(self, encoded: str) -> List[np.ndarray]:
        try:
            expected_bytes = sum(4 + int(np.prod(shape)) * 4 for _, shape in LAYER_SCHEMA)
            if len(encoded) > 2 * expected_bytes:
                raise ValueError("Encoded payload exceeds head contract")
            compressed = base64.b64decode(encoded, validate=True)
            decoder = zlib.decompressobj()
            combined = decoder.decompress(compressed, expected_bytes + 1)
            if (len(combined) != expected_bytes or not decoder.eof or decoder.unconsumed_tail
                    or decoder.unused_data):
                raise ValueError("Invalid decompressed size or trailing compressed data")
        except Exception as exc:
            raise ValueError("Payload is not valid base64/zlib data") from exc
        offset = 0
        weights: List[np.ndarray] = []
        for name, shape in LAYER_SCHEMA:
            if offset + 4 > len(combined):
                raise ValueError(f"Missing length prefix for {name}")
            size = struct.unpack_from("<I", combined, offset)[0]
            offset += 4
            expected_size = int(np.prod(shape)) * np.dtype("<f4").itemsize
            if size != expected_size:
                raise ValueError(f"Invalid byte length for {name}: expected {expected_size}, got {size}")
            if offset + size > len(combined):
                raise ValueError(f"Truncated tensor payload for {name}")
            value = np.frombuffer(combined[offset : offset + size], dtype="<f4").copy().reshape(shape)
            if not np.all(np.isfinite(value)):
                raise ValueError(f"Non-finite values in {name}")
            weights.append(value)
            offset += size
        if offset != len(combined):
            raise ValueError("Unexpected trailing bytes in weight payload")
        return weights

    def get_schema(self) -> dict:
        return {
            "schema_version": 1,
            "serialization": "base64(zlib(concat(uint32_le_byte_length + float32_le_tensor)))",
            "input_preprocessing": self.input_preprocessing,
            "trainable_layers": ["w2", "b2"],
            "backbone_sha256": self.backbone_sha256,
            "task": "single_label_multiclass",
            "decision_rule": "argmax",
            "num_classes": NUM_CLASSES,
            "labels": CLASS_LABELS,
            "layers": [
                {"name": name, "shape": list(shape), "dtype": "float32"}
                for name, shape in LAYER_SCHEMA
            ],
        }

    def update_global_weights(self, new_weights: List[np.ndarray]) -> None:
        if len(new_weights) != len(LAYER_SCHEMA):
            raise ValueError(f"Expected {len(LAYER_SCHEMA)} tensors, got {len(new_weights)}")
        validated: List[np.ndarray] = []
        for value, (name, shape) in zip(new_weights, LAYER_SCHEMA):
            array = np.asarray(value, dtype=np.float32)
            if array.shape != shape:
                raise ValueError(f"{name}: expected {shape}, got {array.shape}")
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name}: contains non-finite values")
            validated.append(array.copy())
        next_version = self.current_version + 1
        delta = [new - old for new, old in zip(validated, self.global_weights)]
        self._save_snapshot(validated, next_version)
        self.last_delta = delta
        self.global_weights = validated
        self.current_version = next_version
        logging.info("Global model updated to v%s", self.current_version)

    def get_serialized_delta(self) -> str:
        if not getattr(self, "last_delta", None):
            return self.get_serialized_weights()
        byte_chunks = []
        for delta, (_, shape) in zip(self.last_delta, LAYER_SCHEMA):
            layer_bytes = delta.reshape(shape).astype("<f4", copy=False).tobytes()
            byte_chunks.append(struct.pack("<I", len(layer_bytes)) + layer_bytes)
        return base64.b64encode(zlib.compress(b"".join(byte_chunks), level=6)).decode("ascii")

    def get_weight_shapes(self) -> List[Tuple[int, ...]]:
        return [shape for _, shape in LAYER_SCHEMA]

    def get_total_parameters(self) -> int:
        return int(sum(np.prod(shape) for _, shape in LAYER_SCHEMA))
