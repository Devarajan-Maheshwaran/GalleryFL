"""Validation of the existing four-tensor protocol, not a new FL algorithm."""
import numpy as np

from fl_math import l2_norm


def verify_integrity(weights, reference) -> tuple[bool, str, float]:
    if len(weights) != len(reference) or len(reference) != 4:
        return False, "layer_count", 0.0
    for value, original in zip(weights, reference):
        if value.shape != original.shape:
            return False, "shape", 0.0
        if not np.isfinite(value).all():
            return False, "non_finite", 0.0
    if any(not np.array_equal(weights[i], reference[i]) for i in (0, 1)):
        return False, "frozen_layer_modified", 0.0
    norm = l2_norm([w.astype(np.float64) - g.astype(np.float64) for w, g in zip(weights, reference)])
    if not np.isfinite(norm) or norm > 100.0:
        return False, "excessive_norm", norm
    if norm < 1e-9:
        return False, "zero_delta", norm
    return True, "", norm


def usable_evaluation(report: dict) -> bool:
    try:
        return bool(report.get("available") and all(
            np.isfinite(report[name]) for name in ("accuracy", "macro_f1", "loss")
        ) and 0 <= report["accuracy"] <= 1 and 0 <= report["macro_f1"] <= 1 and report["loss"] >= 0)
    except (KeyError, TypeError, ValueError):
        return False


def candidate_decision(before: dict, after: dict, *, human_labels: bool,
                       baseline_f1: float, max_f1_drop: float = 0.01,
                       min_unlabeled_gain: float = 1e-6) -> str:
    """Keep the existing F1 guard, but fail closed and anchor human tolerance.

    The validation cache is repeatedly used for selection, NOT an untouched
    test set. Passing this guard cannot establish private-gallery accuracy.
    """
    if not usable_evaluation(before) or not usable_evaluation(after):
        return "validation_unavailable"
    if not np.isfinite(baseline_f1):
        return "validation_unavailable"
    floor = (baseline_f1 - max_f1_drop if human_labels
             else before["macro_f1"] + min_unlabeled_gain)
    return "committed" if after["macro_f1"] >= floor else "validation_regression"
