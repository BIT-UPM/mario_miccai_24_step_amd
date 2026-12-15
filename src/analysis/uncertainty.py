"""Uncertainty decomposition, error-detection, and selective classification metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score, roc_auc_score

from ..common.metrics import compute_task_metrics


def _entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(probs, eps, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def compute_case_uncertainty_metrics(probs_tta: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-case probability and TTA uncertainty metrics from ``probs_tta (N, T, C)``.

    Pass ``0`` is assumed to be the clean deterministic pass and passes ``1..T-1`` are stochastic
    TTA passes.
    """
    probs_tta = np.asarray(probs_tta, dtype=np.float64)
    n_samples, n_passes, n_classes = probs_tta.shape
    max_entropy = np.log(float(n_classes))

    probs_clean = probs_tta[:, 0, :]
    probs_mean = probs_tta.mean(axis=1)

    pred_clean = probs_clean.argmax(axis=1)
    pred_tta = probs_mean.argmax(axis=1)

    # Top-1 confidence and top-1 minus top-2 margin
    sorted_clean = np.sort(probs_clean, axis=1)
    conf_clean = sorted_clean[:, -1]
    margin_clean = sorted_clean[:, -1] - sorted_clean[:, -2]

    sorted_tta = np.sort(probs_mean, axis=1)
    conf_tta = sorted_tta[:, -1]
    margin_tta = sorted_tta[:, -1] - sorted_tta[:, -2]

    # Entropy decomposition: Total = Aleatoric + Epistemic (BALD / Mutual Information)
    predictive_entropy = _entropy(probs_mean)
    predictive_entropy_norm = predictive_entropy / max_entropy
    pass_entropies = _entropy(probs_tta)  # (N, T)
    aleatoric_entropy = pass_entropies.mean(axis=1)
    epistemic_mi = np.maximum(0.0, predictive_entropy - aleatoric_entropy)

    # Probability dispersion across TTA passes
    probs_std = probs_tta.std(axis=1, ddof=0)  # (N, C)
    pred_class_std = probs_std[np.arange(n_samples), pred_tta]
    mean_class_std = probs_std.mean(axis=1)

    # Pass-level argmax agreement and flip rate relative to clean pass
    pass_preds = probs_tta.argmax(axis=2)  # (N, T)
    tta_agreement = (pass_preds == pred_tta[:, None]).mean(axis=1)
    if n_passes > 1:
        tta_flip_rate_vs_clean = (pass_preds[:, 1:] != pred_clean[:, None]).mean(axis=1)
    else:
        tta_flip_rate_vs_clean = np.zeros(n_samples, dtype=np.float64)

    return {
        "pred_clean": pred_clean.astype(np.int64),
        "pred_tta": pred_tta.astype(np.int64),
        "conf_clean": conf_clean,
        "margin_clean": margin_clean,
        "conf_tta": conf_tta,
        "margin_tta": margin_tta,
        "predictive_entropy": predictive_entropy,
        "predictive_entropy_norm": predictive_entropy_norm,
        "aleatoric_entropy": aleatoric_entropy,
        "epistemic_mi": epistemic_mi,
        "pred_class_std": pred_class_std,
        "mean_class_std": mean_class_std,
        "tta_agreement": tta_agreement,
        "tta_flip_rate_vs_clean": tta_flip_rate_vs_clean,
    }


def summarize_uncertainty_by_correctness(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty_dict: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compare uncertainty signals between correct and incorrect predictions via Mann-Whitney U."""
    correct_mask = np.asarray(y_true) == np.asarray(y_pred)
    error_mask = ~correct_mask
    n_correct = int(correct_mask.sum())
    n_error = int(error_mask.sum())

    metrics_to_test = [
        "conf_clean",
        "conf_tta",
        "margin_tta",
        "predictive_entropy",
        "aleatoric_entropy",
        "epistemic_mi",
        "pred_class_std",
        "tta_agreement",
        "tta_flip_rate_vs_clean",
    ]
    summary: dict[str, Any] = {"n_correct": n_correct, "n_error": n_error, "signals": {}}

    for name in metrics_to_test:
        vals = np.asarray(uncertainty_dict[name], dtype=np.float64)
        v_corr = vals[correct_mask]
        v_err = vals[error_mask]

        if n_correct > 0 and n_error > 0:
            stat = mannwhitneyu(v_err, v_corr, alternative="two-sided")
            # Rank-biserial correlation r in [-1, 1]: positive means errors tend to have larger values
            r_effect = float((2.0 * stat.statistic) / (n_error * n_correct) - 1.0)
            p_val = float(stat.pvalue)
        else:
            r_effect = float("nan")
            p_val = float("nan")

        summary["signals"][name] = {
            "correct_mean": float(np.mean(v_corr)) if n_correct else float("nan"),
            "correct_median": float(np.median(v_corr)) if n_correct else float("nan"),
            "correct_iqr": float(np.percentile(v_corr, 75) - np.percentile(v_corr, 25)) if n_correct else float("nan"),
            "error_mean": float(np.mean(v_err)) if n_error else float("nan"),
            "error_median": float(np.median(v_err)) if n_error else float("nan"),
            "error_iqr": float(np.percentile(v_err, 75) - np.percentile(v_err, 25)) if n_error else float("nan"),
            "mann_whitney_p": p_val,
            "rank_biserial_r": r_effect,
        }
    return summary


def compute_error_detection_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty_dict: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Evaluate how well each uncertainty signal separates errors (1) from correct predictions (0)."""
    is_error = (np.asarray(y_true) != np.asarray(y_pred)).astype(np.int64)
    if is_error.sum() == 0 or is_error.sum() == len(is_error):
        return {}

    scores = {
        "1 - conf_clean": 1.0 - uncertainty_dict["conf_clean"],
        "1 - conf_tta": 1.0 - uncertainty_dict["conf_tta"],
        "1 - margin_tta": 1.0 - uncertainty_dict["margin_tta"],
        "predictive_entropy": uncertainty_dict["predictive_entropy"],
        "aleatoric_entropy": uncertainty_dict["aleatoric_entropy"],
        "epistemic_mi": uncertainty_dict["epistemic_mi"],
        "pred_class_std": uncertainty_dict["pred_class_std"],
        "1 - tta_agreement": 1.0 - uncertainty_dict["tta_agreement"],
    }

    results: dict[str, dict[str, float]] = {}
    for name, signal in scores.items():
        results[name] = {
            "auroc": float(roc_auc_score(is_error, signal)),
            "auprc": float(average_precision_score(is_error, signal)),
        }
    return results


def compute_selective_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty_dict: dict[str, np.ndarray],
    task: int,
    coverages: list[float] | None = None,
) -> dict[str, Any]:
    """Compute risk-coverage curves, AURC, and E-AURC for selective abstention by uncertainty."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n = len(y_true)
    errors = (y_true != y_pred).astype(np.float64)

    if coverages is None:
        coverages = [round(c, 2) for c in np.linspace(1.0, 0.2, 17)]

    signals = {
        "predictive_entropy": uncertainty_dict["predictive_entropy"],
        "epistemic_mi": uncertainty_dict["epistemic_mi"],
        "aleatoric_entropy": uncertainty_dict["aleatoric_entropy"],
        "1 - conf_tta": 1.0 - uncertainty_dict["conf_tta"],
        "1 - margin_tta": 1.0 - uncertainty_dict["margin_tta"],
        "pred_class_std": uncertainty_dict["pred_class_std"],
    }

    # Exact oracle AURC (rejects all errors first)
    err_rate = float(errors.mean())
    oracle_order = np.argsort(errors, kind="mergesort")
    oracle_cum_risk = np.cumsum(errors[oracle_order]) / np.arange(1, n + 1)
    oracle_aurc = float(oracle_cum_risk.mean())

    curves: dict[str, list[dict[str, float | int]]] = {}
    aurc_summary: dict[str, dict[str, float]] = {}

    for sig_name, sig_vals in signals.items():
        # Sort ascending: keep lowest-uncertainty samples first
        order = np.argsort(sig_vals, kind="mergesort")
        sorted_errors = errors[order]
        cum_risk = np.cumsum(sorted_errors) / np.arange(1, n + 1)
        aurc = float(cum_risk.mean())
        e_aurc = float(aurc - oracle_aurc)
        aurc_summary[sig_name] = {
            "aurc": aurc,
            "e_aurc": e_aurc,
            "oracle_aurc": oracle_aurc,
            "full_risk": err_rate,
        }

        rows: list[dict[str, float | int]] = []
        for cov in coverages:
            k = max(1, int(round(cov * n)))
            idx = order[:k]
            m = compute_task_metrics(y_true[idx], y_pred[idx], task=task, include_confusion_matrix=False)
            risk = float(errors[idx].mean())
            row: dict[str, float | int] = {
                "coverage": float(cov),
                "n_retained": int(k),
                "risk": risk,
                "accuracy": float(1.0 - risk),
                "F1_score": float(m["F1_score"]),
                "Rk-correlation": float(m["Rk-correlation"]),
                "Specificity": float(m["Specificity"]),
                "Mean_metric": float(m["Mean_metric"]),
            }
            if task == 2:
                row["Quadratic-weighted_Kappa"] = float(m["Quadratic-weighted_Kappa"])
            rows.append(row)
        curves[sig_name] = rows

    return {
        "oracle_aurc": oracle_aurc,
        "full_coverage_risk": err_rate,
        "aurc_summary": aurc_summary,
        "curves": curves,
    }
