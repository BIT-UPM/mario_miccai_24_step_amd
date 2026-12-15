"""Diagnostic probability calibration metrics and reliability bin statistics."""

from __future__ import annotations

from typing import Any

import numpy as np


def _compute_reliability_bins(
    confidences: np.ndarray,
    correctness: np.ndarray,
    n_bins: int = 15,
    adaptive: bool = False,
) -> tuple[float, float, list[dict[str, float | int]]]:
    """Compute ECE, MCE, and per-bin calibration statistics."""
    n = len(confidences)
    if n == 0:
        return 0.0, 0.0, []

    if adaptive:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(confidences, quantiles)
        edges[0] = 0.0
        edges[-1] = 1.0
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    mce = 0.0
    bins_info: list[dict[str, float | int]] = []

    for b in range(n_bins):
        lo = float(edges[b])
        hi = float(edges[b + 1])
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)

        count = int(mask.sum())
        if count == 0:
            bins_info.append(
                {
                    "bin_idx": b,
                    "lower": lo,
                    "upper": hi,
                    "count": 0,
                    "mean_confidence": float("nan"),
                    "empirical_accuracy": float("nan"),
                    "gap": float("nan"),
                }
            )
            continue

        mean_conf = float(confidences[mask].mean())
        emp_acc = float(correctness[mask].mean())
        gap = abs(emp_acc - mean_conf)
        ece += (count / n) * gap
        mce = max(mce, gap)
        bins_info.append(
            {
                "bin_idx": b,
                "lower": lo,
                "upper": hi,
                "count": count,
                "mean_confidence": mean_conf,
                "empirical_accuracy": emp_acc,
                "gap": float(gap),
            }
        )

    return float(ece), float(mce), bins_info


def compute_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute top-label ECE, adaptive ECE, MCE, Classwise-ECE, Brier score, and NLL."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    n_samples, n_classes = probs.shape

    y_pred = probs.argmax(axis=1)
    confidences = probs.max(axis=1)
    correctness = (y_pred == y_true).astype(np.float64)

    ece, mce, bins_uniform = _compute_reliability_bins(confidences, correctness, n_bins=n_bins, adaptive=False)
    ada_ece, _, bins_adaptive = _compute_reliability_bins(confidences, correctness, n_bins=n_bins, adaptive=True)

    # Multi-class Brier score and per-class binary Brier scores
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(n_samples), y_true] = 1.0
    brier_multiclass = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    brier_per_class = [float(np.mean((probs[:, c] - one_hot[:, c]) ** 2)) for c in range(n_classes)]

    # Negative Log-Likelihood
    eps = 1e-12
    true_probs = np.clip(probs[np.arange(n_samples), y_true], eps, 1.0)
    nll = float(-np.mean(np.log(true_probs)))

    # Classwise ECE and per-class reliability bins
    classwise_ece_list: list[float] = []
    classwise_bins: dict[str, list[dict[str, float | int]]] = {}
    for c in range(n_classes):
        c_probs = probs[:, c]
        c_true = (y_true == c).astype(np.float64)
        c_ece, _, c_bins = _compute_reliability_bins(c_probs, c_true, n_bins=n_bins, adaptive=False)
        classwise_ece_list.append(c_ece)
        classwise_bins[str(c)] = c_bins

    mean_conf = float(confidences.mean())
    accuracy = float(correctness.mean())

    return {
        "accuracy": accuracy,
        "mean_confidence": mean_conf,
        "overconfidence_gap": float(mean_conf - accuracy),
        "ece": ece,
        "adaptive_ece": ada_ece,
        "mce": mce,
        "classwise_ece_macro": float(np.mean(classwise_ece_list)),
        "classwise_ece_per_class": {str(c): float(v) for c, v in enumerate(classwise_ece_list)},
        "brier_score": brier_multiclass,
        "brier_per_class": {str(c): float(v) for c, v in enumerate(brier_per_class)},
        "nll": nll,
        "n_bins": n_bins,
        "reliability_bins_uniform": bins_uniform,
        "reliability_bins_adaptive": bins_adaptive,
        "classwise_reliability_bins": classwise_bins,
    }
