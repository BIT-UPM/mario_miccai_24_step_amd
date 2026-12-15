"""Publication-ready PNG visualizations (300 DPI) for probability, calibration, uncertainty, and error analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .diagnostics import get_class_names

PALETTE = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#17becf"]


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "savefig.dpi": 300,
        }
    )


def _save_png(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_probability_distributions(
    y_true: np.ndarray,
    probs_tta_mean: np.ndarray,
    uncertainty_dict: dict[str, np.ndarray],
    task: int,
    out_dir: Path,
) -> Path:
    """Plot per-class probability separation (true vs non-true) and confidence/margin by correctness."""
    _configure_style()
    class_names = get_class_names(task)
    n_classes = len(class_names)
    y_pred = probs_tta_mean.argmax(axis=1)
    correct = y_true == y_pred

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # (A) Per-class predicted probability when True vs False
    ax = axes[0, 0]
    positions_pos = np.arange(n_classes) * 2.4
    positions_neg = positions_pos + 0.85
    data_pos = [probs_tta_mean[y_true == c, c] for c in range(n_classes)]
    data_neg = [probs_tta_mean[y_true != c, c] for c in range(n_classes)]

    bp1 = ax.boxplot(
        data_pos, positions=positions_pos, widths=0.65, patch_artist=True, showfliers=False,
        medianprops={"color": "black", "linewidth": 1.5},
    )
    bp2 = ax.boxplot(
        data_neg, positions=positions_neg, widths=0.65, patch_artist=True, showfliers=False,
        medianprops={"color": "black", "linewidth": 1.5},
    )
    for patch in bp1["boxes"]:
        patch.set_facecolor("#2b8cbe")
        patch.set_alpha(0.8)
    for patch in bp2["boxes"]:
        patch.set_facecolor("#bdbdbd")
        patch.set_alpha(0.75)

    ax.set_xticks(positions_pos + 0.425)
    ax.set_xticklabels([f"{c}: {class_names[c]}" for c in range(n_classes)])
    ax.set_ylabel("Predicted Probability (TTA Mean)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Per-Class Probability Separability (True vs. Non-True)")
    ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["True class = c", "True class != c"], loc="upper right")

    # (B) Predicted probability assigned to the true class, per true class
    ax = axes[0, 1]
    bins = np.linspace(0, 1, 25)
    for c in range(n_classes):
        vals = probs_tta_mean[y_true == c, c]
        ax.hist(
            vals, bins=bins, density=True, histtype="step", linewidth=2.0,
            color=PALETTE[c], label=f"{class_names[c]} (n={len(vals)}, med={np.median(vals):.2f})",
        )
    ax.set_xlabel("Assigned Probability to Ground-Truth Class $P(y_{true})$")
    ax.set_ylabel("Density")
    ax.set_title("Ground-Truth Class Probability Distribution")
    ax.legend(loc="upper center")

    # (C) Confidence histogram: Correct vs Error
    ax = axes[1, 0]
    conf = uncertainty_dict["conf_tta"]
    ax.hist(conf[correct], bins=bins, density=True, alpha=0.55, color="#2ca02c", label=f"Correct (n={correct.sum()})")
    ax.hist(conf[~correct], bins=bins, density=True, alpha=0.55, color="#d62728", label=f"Error (n={(~correct).sum()})")
    ax.axvline(conf[correct].mean(), color="#1b7837", linestyle="--", linewidth=1.5)
    ax.axvline(conf[~correct].mean(), color="#a50f15", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Max Predicted Probability (TTA Confidence)")
    ax.set_ylabel("Density")
    ax.set_title("Confidence Distribution: Correct vs. Misclassified")
    ax.legend(loc="upper left")

    # (D) Top-1 minus Top-2 Margin histogram: Correct vs Error
    ax = axes[1, 1]
    margin = uncertainty_dict["margin_tta"]
    ax.hist(margin[correct], bins=bins, density=True, alpha=0.55, color="#2ca02c", label="Correct")
    ax.hist(margin[~correct], bins=bins, density=True, alpha=0.55, color="#d62728", label="Error")
    ax.set_xlabel("Probability Margin ($p_{(1)} - p_{(2)}$)")
    ax.set_ylabel("Density")
    ax.set_title("Decision Margin Distribution: Correct vs. Misclassified")
    ax.legend(loc="upper center")

    fig.suptitle(f"MARIO Task {task} — Probability & Margin Distributions (Test Set)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = out_dir / "01_probability_distributions.png"
    _save_png(fig, out_path)
    return out_path


def plot_roc_pr_curves(
    y_true: np.ndarray,
    probs_clean: np.ndarray,
    probs_tta: np.ndarray,
    task: int,
    out_dir: Path,
) -> Path:
    """Plot One-vs-Rest ROC and Precision-Recall curves per class (Clean vs. TTA)."""
    _configure_style()
    class_names = get_class_names(task)
    n_classes = len(class_names)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # ROC curves
    ax = axes[0]
    for c in range(n_classes):
        y_bin = (y_true == c).astype(int)
        fpr_t, tpr_t, _ = roc_curve(y_bin, probs_tta[:, c])
        auc_t = roc_auc_score(y_bin, probs_tta[:, c])
        fpr_c, tpr_c, _ = roc_curve(y_bin, probs_clean[:, c])
        auc_c = roc_auc_score(y_bin, probs_clean[:, c])
        ax.plot(fpr_t, tpr_t, color=PALETTE[c], lw=2.0, label=f"{class_names[c]} (TTA={auc_t:.3f}, Clean={auc_c:.3f})")
        ax.plot(fpr_c, tpr_c, color=PALETTE[c], lw=1.2, linestyle="--", alpha=0.6)
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("One-vs-Rest ROC Curves (Solid: TTA, Dashed: Clean)")
    ax.legend(loc="lower right")

    # PR curves
    ax = axes[1]
    for c in range(n_classes):
        y_bin = (y_true == c).astype(int)
        prec_t, rec_t, _ = precision_recall_curve(y_bin, probs_tta[:, c])
        ap_t = average_precision_score(y_bin, probs_tta[:, c])
        prec_c, rec_c, _ = precision_recall_curve(y_bin, probs_clean[:, c])
        ap_c = average_precision_score(y_bin, probs_clean[:, c])
        prev = y_bin.mean()
        ax.plot(rec_t, prec_t, color=PALETTE[c], lw=2.0, label=f"{class_names[c]} (AP TTA={ap_t:.3f}, Clean={ap_c:.3f}, prev={prev:.2f})")
        ax.plot(rec_c, prec_c, color=PALETTE[c], lw=1.2, linestyle="--", alpha=0.6)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("One-vs-Rest Precision–Recall Curves (Solid: TTA, Dashed: Clean)")
    ax.legend(loc="lower left")

    fig.suptitle(f"MARIO Task {task} — Per-Class Discriminative Separability (Test Set)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = out_dir / "02_roc_pr_curves.png"
    _save_png(fig, out_path)
    return out_path


def plot_calibration_reliability(
    cal_clean: dict[str, Any],
    cal_tta: dict[str, Any],
    task: int,
    out_dir: Path,
) -> Path:
    """Plot overall (Clean vs TTA) and per-class reliability diagrams."""
    _configure_style()
    class_names = get_class_names(task)
    n_classes = len(class_names)

    fig, axes = plt.subplots(1, n_classes + 1, figsize=(4.2 * (n_classes + 1), 4.5))

    # Overall reliability diagram
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.1, alpha=0.7, label="Perfect")

    for label, cal, color, marker in [
        (f"Clean (ECE={cal_clean['ece']:.3f}, Brier={cal_clean['brier_score']:.3f})", cal_clean, "#ff7f0e", "s"),
        (f"TTA   (ECE={cal_tta['ece']:.3f}, Brier={cal_tta['brier_score']:.3f})", cal_tta, "#1f77b4", "o"),
    ]:
        bins = [b for b in cal["reliability_bins_uniform"] if b["count"] > 0]
        xs = [b["mean_confidence"] for b in bins]
        ys = [b["empirical_accuracy"] for b in bins]
        ax.plot(xs, ys, marker=marker, lw=2.0, markersize=5, color=color, label=label)

    # Subtle count bars at bottom
    bins_t = cal_tta["reliability_bins_uniform"]
    total = sum(b["count"] for b in bins_t)
    centers = [(b["lower"] + b["upper"]) / 2.0 for b in bins_t]
    heights = [b["count"] / max(1, total) for b in bins_t]
    ax.bar(centers, heights, width=1.0 / len(bins_t) * 0.85, alpha=0.18, color="#1f77b4")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Overall Top-Label Calibration")
    ax.legend(loc="upper left", fontsize=7.5)

    # Per-class reliability diagrams
    for c in range(n_classes):
        ax = axes[c + 1]
        ax.plot([0, 1], [0, 1], "k--", lw=1.1, alpha=0.7)
        for prefix, cal, color, ls in [("Clean", cal_clean, "#ff7f0e", "--"), ("TTA", cal_tta, PALETTE[c], "-")]:
            bins = [b for b in cal["classwise_reliability_bins"][str(c)] if b["count"] > 0]
            xs = [b["mean_confidence"] for b in bins]
            ys = [b["empirical_accuracy"] for b in bins]
            ece_c = cal["classwise_ece_per_class"][str(c)]
            ax.plot(xs, ys, marker="o", lw=1.8, linestyle=ls, markersize=4, color=color, label=f"{prefix} ECE={ece_c:.3f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel(f"Predicted $P(y={c})$")
        if c == 0:
            ax.set_ylabel("Empirical Class Frequency")
        ax.set_title(f"Class {c}: {class_names[c]}")
        ax.legend(loc="upper left", fontsize=7.5)

    fig.suptitle(
        f"MARIO Task {task} — Reliability Diagrams (Clean NLL={cal_clean['nll']:.3f} vs. TTA NLL={cal_tta['nll']:.3f})",
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "03_calibration_reliability.png"
    _save_png(fig, out_path)
    return out_path


def plot_confusion_and_uncertainty(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty_dict: dict[str, np.ndarray],
    task: int,
    out_dir: Path,
) -> Path:
    """Plot row-normalized confusion matrix alongside per-cell mean confidence and predictive entropy."""
    _configure_style()
    class_names = get_class_names(task)
    labels = sorted(class_names.keys())
    names = [class_names[c] for c in labels]
    n_c = len(labels)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm / np.maximum(1, cm.sum(axis=1, keepdims=True))

    conf_mat = np.full((n_c, n_c), np.nan)
    ent_mat = np.full((n_c, n_c), np.nan)
    for i, t in enumerate(labels):
        for j, p in enumerate(labels):
            mask = (y_true == t) & (y_pred == p)
            if mask.any():
                conf_mat[i, j] = uncertainty_dict["conf_tta"][mask].mean()
                ent_mat[i, j] = uncertainty_dict["predictive_entropy"][mask].mean()

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # (1) Confusion matrix
    im0 = axes[0].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(n_c):
        for j in range(n_c):
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            axes[0].text(j, i, f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)", ha="center", va="center", color=color, fontsize=9)
    axes[0].set_title("Confusion Matrix (TTA Ensemble)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # (2) Mean confidence per cell
    im1 = axes[1].imshow(conf_mat, cmap="YlGn", vmin=0.3, vmax=1.0)
    for i in range(n_c):
        for j in range(n_c):
            val = conf_mat[i, j]
            txt = "—" if np.isnan(val) else f"{val:.2f}"
            color = "white" if (not np.isnan(val) and val > 0.78) else "black"
            axes[1].text(j, i, txt, ha="center", va="center", color=color, fontsize=9.5)
    axes[1].set_title("Mean Confidence per (True, Pred) Pair")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # (3) Mean predictive entropy per cell
    max_ent = np.log(n_c)
    im2 = axes[2].imshow(ent_mat, cmap="OrRd", vmin=0.0, vmax=max_ent)
    for i in range(n_c):
        for j in range(n_c):
            val = ent_mat[i, j]
            txt = "—" if np.isnan(val) else f"{val:.2f}"
            color = "white" if (not np.isnan(val) and val > 0.65 * max_ent) else "black"
            axes[2].text(j, i, txt, ha="center", va="center", color=color, fontsize=9.5)
    axes[2].set_title("Mean Predictive Entropy per Pair")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.grid(False)
        ax.set_xticks(range(n_c))
        ax.set_yticks(range(n_c))
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_yticklabels(names)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")

    fig.suptitle(f"MARIO Task {task} — Confusion Matrix & Cell-Wise Uncertainty", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "04_confusion_and_uncertainty.png"
    _save_png(fig, out_path)
    return out_path


def plot_uncertainty_decomposition(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty_dict: dict[str, np.ndarray],
    uncertainty_summary: dict[str, Any],
    task: int,
    out_dir: Path,
) -> Path:
    """Plot predictive entropy, aleatoric, epistemic MI, and TTA agreement by correctness & per class."""
    _configure_style()
    class_names = get_class_names(task)
    n_classes = len(class_names)
    correct = y_true == y_pred

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # (A) Correct vs Error boxplots across uncertainty metrics
    ax = axes[0, 0]
    sig_keys = ["predictive_entropy", "aleatoric_entropy", "epistemic_mi", "pred_class_std"]
    sig_labels = ["Predictive\nEntropy", "Aleatoric\nEntropy", "Epistemic\n(MI / BALD)", "Pred. Class\nStd"]
    pos_c = np.arange(len(sig_keys)) * 2.4
    pos_e = pos_c + 0.85

    bp_c = ax.boxplot(
        [uncertainty_dict[k][correct] for k in sig_keys], positions=pos_c, widths=0.65,
        patch_artist=True, showfliers=False, medianprops={"color": "black", "lw": 1.5},
    )
    bp_e = ax.boxplot(
        [uncertainty_dict[k][~correct] for k in sig_keys], positions=pos_e, widths=0.65,
        patch_artist=True, showfliers=False, medianprops={"color": "black", "lw": 1.5},
    )
    for p in bp_c["boxes"]:
        p.set_facecolor("#2ca02c")
        p.set_alpha(0.75)
    for p in bp_e["boxes"]:
        p.set_facecolor("#d62728")
        p.set_alpha(0.75)

    ax.set_xticks(pos_c + 0.425)
    xlabels = []
    for k, lbl in zip(sig_keys, sig_labels):
        r = uncertainty_summary["signals"][k]["rank_biserial_r"]
        xlabels.append(f"{lbl}\n(r={r:+.2f})")
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Uncertainty Value")
    ax.set_title("Uncertainty Decomposition: Correct vs. Error")
    ax.legend([bp_c["boxes"][0], bp_e["boxes"][0]], ["Correct", "Error"], loc="upper right")

    # (B) Per-class stacked bar of mean Aleatoric + Epistemic MI (= Predictive Entropy)
    ax = axes[0, 1]
    alea_means = [uncertainty_dict["aleatoric_entropy"][y_true == c].mean() for c in range(n_classes)]
    epis_means = [uncertainty_dict["epistemic_mi"][y_true == c].mean() for c in range(n_classes)]
    x = np.arange(n_classes)
    ax.bar(x, alea_means, width=0.55, color="#4292c6", label="Aleatoric (Expected Entropy)")
    ax.bar(x, epis_means, width=0.55, bottom=alea_means, color="#ef6548", label="Epistemic (Mutual Information)")
    totals = [a + e for a, e in zip(alea_means, epis_means)]
    ymax = max(totals) * 1.28 if totals else 1.0
    ax.set_ylim(0, ymax)
    for i, tot in enumerate(totals):
        ax.text(i, tot + ymax * 0.02, f"{tot:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}: {class_names[c]}" for c in range(n_classes)])
    ax.set_ylabel("Mean Entropy (nats)")
    ax.set_title("Per-Class Aleatoric vs. Epistemic Uncertainty")
    ax.legend(loc="upper right")

    # (C) Predictive Entropy vs Epistemic MI scatter (subsampled if >3000 for readability)
    ax = axes[1, 0]
    rng = np.random.default_rng(100)
    idx_corr = np.where(correct)[0]
    idx_err = np.where(~correct)[0]
    if len(idx_corr) > 1500:
        idx_corr = rng.choice(idx_corr, 1500, replace=False)
    if len(idx_err) > 1500:
        idx_err = rng.choice(idx_err, 1500, replace=False)
    ax.scatter(
        uncertainty_dict["aleatoric_entropy"][idx_corr],
        uncertainty_dict["epistemic_mi"][idx_corr],
        s=10, alpha=0.35, color="#2ca02c", label="Correct",
    )
    ax.scatter(
        uncertainty_dict["aleatoric_entropy"][idx_err],
        uncertainty_dict["epistemic_mi"][idx_err],
        s=14, alpha=0.55, color="#d62728", label="Error",
    )
    ax.set_xlabel("Aleatoric Uncertainty (Expected Entropy)")
    ax.set_ylabel("Epistemic Uncertainty (Mutual Information)")
    ax.set_title("Aleatoric vs. Epistemic Uncertainty Landscape")
    ax.legend(loc="upper right")

    # (D) TTA Agreement distribution: Correct vs Error
    ax = axes[1, 1]
    agree = uncertainty_dict["tta_agreement"]
    bins = np.linspace(0.25, 1.0, 16)
    ax.hist(agree[correct], bins=bins, density=True, alpha=0.55, color="#2ca02c", label=f"Correct (mean={agree[correct].mean():.3f})")
    ax.hist(agree[~correct], bins=bins, density=True, alpha=0.55, color="#d62728", label=f"Error (mean={agree[~correct].mean():.3f})")
    ax.set_xlabel("TTA Pass Agreement Fraction")
    ax.set_ylabel("Density")
    ax.set_title("TTA Prediction Consistency: Correct vs. Error")
    ax.legend(loc="upper left")

    fig.suptitle(f"MARIO Task {task} — TTA Uncertainty Analysis (T=16 Passes)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = out_dir / "05_uncertainty_decomposition.png"
    _save_png(fig, out_path)
    return out_path


def plot_selective_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty_dict: dict[str, np.ndarray],
    selective_results: dict[str, Any],
    error_det: dict[str, dict[str, float]],
    task: int,
    out_dir: Path,
) -> Path:
    """Plot Risk-Coverage curves, MARIO Mean Metric vs Coverage, and Error-Detection ROC."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    plot_signals = [
        ("predictive_entropy", "Predictive Entropy", "#1f77b4"),
        ("aleatoric_entropy", "Aleatoric Entropy", "#2ca02c"),
        ("epistemic_mi", "Epistemic MI", "#d62728"),
        ("1 - conf_tta", "1 - Confidence (TTA)", "#9467bd"),
        ("pred_class_std", "Pred. Std", "#ff7f0e"),
    ]

    # (1) Risk-Coverage curve
    ax = axes[0]
    for key, label, color in plot_signals:
        df_c = pd.DataFrame(selective_results["curves"][key])
        aurc = selective_results["aurc_summary"][key]["aurc"]
        ax.plot(df_c["coverage"] * 100, df_c["risk"] * 100, marker="o", ms=3.5, lw=1.8, color=color, label=f"{label} (AURC={aurc:.3f})")
    # Oracle reference line
    covs = np.linspace(0.2, 1.0, 50)
    full_risk = selective_results["full_coverage_risk"]
    oracle_risk = np.maximum(0.0, (covs - (1.0 - full_risk)) / covs)
    ax.plot(covs * 100, oracle_risk * 100, "k--", lw=1.3, label=f"Oracle (AURC={selective_results['oracle_aurc']:.3f})")
    ax.set_xlabel("Coverage (% Retained Cases)")
    ax.set_ylabel("Selective Risk (% Error Rate)")
    ax.set_title("Risk–Coverage Curve (Lower is Better)")
    ax.invert_xaxis()
    ax.legend(loc="upper right", fontsize=7.5)

    # (2) MARIO Mean Metric vs Coverage
    ax = axes[1]
    for key, label, color in plot_signals:
        df_c = pd.DataFrame(selective_results["curves"][key])
        ax.plot(df_c["coverage"] * 100, df_c["Mean_metric"], marker="o", ms=3.5, lw=1.8, color=color, label=label)
    ax.set_xlabel("Coverage (% Retained Cases)")
    ax.set_ylabel("MARIO Mean Metric")
    ax.set_title("Selective MARIO Mean Metric vs. Coverage")
    ax.invert_xaxis()
    ax.legend(loc="lower left", fontsize=7.5)

    # (3) Error Detection ROC
    ax = axes[2]
    is_error = (y_true != y_pred).astype(int)
    signal_map = {
        "predictive_entropy": uncertainty_dict["predictive_entropy"],
        "aleatoric_entropy": uncertainty_dict["aleatoric_entropy"],
        "epistemic_mi": uncertainty_dict["epistemic_mi"],
        "1 - conf_tta": 1.0 - uncertainty_dict["conf_tta"],
        "pred_class_std": uncertainty_dict["pred_class_std"],
    }
    for key, label, color in plot_signals:
        fpr, tpr, _ = roc_curve(is_error, signal_map[key])
        auroc = error_det[key]["auroc"]
        ax.plot(fpr, tpr, lw=1.8, color=color, label=f"{label} (AUROC={auroc:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Error Detected)")
    ax.set_title("Error-Detection ROC Curve")
    ax.legend(loc="lower right", fontsize=7.5)

    fig.suptitle(f"MARIO Task {task} — Selective Classification & Error Detection", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "06_selective_classification.png"
    _save_png(fig, out_path)
    return out_path


def plot_metadata_stratification(
    strat_df: pd.DataFrame,
    strat_tests: dict[str, Any],
    task: int,
    out_dir: Path,
) -> Path:
    """Plot accuracy and mean predictive entropy across clinical metadata strata."""
    _configure_style()
    variables = list(strat_df["variable"].unique())
    n_vars = len(variables)
    ncols = min(3, n_vars)
    nrows = int(np.ceil(n_vars / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, var in enumerate(variables):
        ax = axes_flat[idx]
        sub = strat_df[strat_df["variable"] == var]
        x = np.arange(len(sub))
        bars = ax.bar(x, sub["accuracy"] * 100, width=0.55, color="#4292c6", alpha=0.85, label="Accuracy (%)")
        for b, n_val in zip(bars, sub["n"]):
            ax.text(
                b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
                f"{b.get_height():.1f}%\n(n={n_val})", ha="center", va="bottom", fontsize=7.5,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(sub["stratum"], rotation=15, ha="right")
        ax.set_ylim(0, 112)
        ax.set_ylabel("Accuracy (%)", color="#2171b5")

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)
        ax2.plot(x, sub["mean_predictive_entropy"], color="#d62728", marker="o", lw=1.8, label="Mean Entropy")
        ax2.set_ylabel("Mean Predictive Entropy", color="#d62728")
        ax2.set_ylim(0, max(0.8, sub["mean_predictive_entropy"].max() * 1.45))

        p_err = strat_tests.get(var, {}).get("error_rate_chi2_p", float("nan"))
        p_txt = f"p={p_err:.1e}" if not np.isnan(p_err) else "p=n/a"
        ax.set_title(f"{var} ({p_txt})")

    for idx in range(n_vars, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(f"MARIO Task {task} — Clinical Metadata Stratification (Accuracy & Uncertainty)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = out_dir / "07_metadata_stratification.png"
    _save_png(fig, out_path)
    return out_path


def plot_error_clustering(
    clustering: dict[str, Any],
    task: int,
    out_dir: Path,
) -> Path:
    """Plot per-volume / per-patient error distributions and Lorenz error-concentration curves."""
    _configure_style()

    if task == 1:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        vol_df = clustering["volume_pair"]["table"]
        pat_df = clustering["patient"]["table"]

        # (1) Volume-pair error rate histogram
        axes[0].hist(vol_df["error_rate"] * 100, bins=20, color="#3182bd", alpha=0.85, edgecolor="white")
        axes[0].axvline(vol_df["error_rate"].mean() * 100, color="#d62728", ls="--", lw=1.5, label=f"Mean={vol_df['error_rate'].mean()*100:.1f}%")
        axes[0].set_xlabel("Volume-Pair Error Rate (%)")
        axes[0].set_ylabel("Number of Volume Pairs")
        axes[0].set_title(f"Volume-Pair Error Rate (N={len(vol_df)}, 0-err={clustering['volume_pair']['summary']['zero_error_units']})")
        axes[0].legend()

        # (2) Patient error rate histogram
        axes[1].hist(pat_df["error_rate"] * 100, bins=15, color="#31a354", alpha=0.85, edgecolor="white")
        axes[1].axvline(pat_df["error_rate"].mean() * 100, color="#d62728", ls="--", lw=1.5, label=f"Mean={pat_df['error_rate'].mean()*100:.1f}%")
        axes[1].set_xlabel("Patient Error Rate (%)")
        axes[1].set_ylabel("Number of Patients")
        axes[1].set_title(f"Patient-Level Error Rate (N={len(pat_df)})")
        axes[1].legend()

        # (3) Lorenz error concentration curves
        ax = axes[2]
        for key, label, color in [
            ("volume_pair", "Volume Pairs", "#1f77b4"),
            ("patient", "Patients", "#2ca02c"),
        ]:
            s = clustering[key]["summary"]
            ax.plot(
                np.array(clustering[key]["lorenz_units"]) * 100,
                np.array(clustering[key]["lorenz_errors"]) * 100,
                lw=2.0, color=color,
                label=f"{label} (Gini={s['gini_error_concentration']:.2f}, top20%={s['top_20pct_units_error_share']*100:.0f}% err)",
            )
        ax.plot([0, 100], [0, 100], "k--", lw=1.0, alpha=0.6, label="Uniform")
        ax.set_xlabel("Cumulative % of Units (Sorted Ascending by Error Count)")
        ax.set_ylabel("Cumulative % of Total Errors")
        ax.set_title("Error Concentration (Lorenz Curve)")
        ax.legend(loc="upper left", fontsize=7.8)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        vol_df = clustering["volume"]["table"]
        by_len = clustering["volume"]["by_slice_count"]
        s = clustering["volume"]["summary"]

        # (1) Volume error rate by original volume slice count
        x = np.arange(len(by_len))
        bars = axes[0].bar(x, by_len["volume_error_rate"] * 100, width=0.55, color="#e6550d", alpha=0.85)
        for b, nv in zip(bars, by_len["n_volumes"]):
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%\n(n={nv})", ha="center", va="bottom", fontsize=8)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"{int(v)} slices" for v in by_len["n_cases"]])
        axes[0].set_ylim(0, 105)
        axes[0].set_ylabel("Volume Error Rate (%)")
        axes[0].set_title("Volume Error Rate by Original B-Scan Count")

        # (2) Volume-level vs Case-level accuracy + confidence comparison
        axes[1].bar(
            ["Volume-Level\n(n=189)", "Case-Level\n(n=5,709)"],
            [s["volume_level_accuracy"] * 100, s["case_level_accuracy"] * 100],
            color=["#3182bd", "#6baed6"], width=0.5,
        )
        for i, val in enumerate([s["volume_level_accuracy"] * 100, s["case_level_accuracy"] * 100]):
            axes[1].text(i, val + 1.5, f"{val:.2f}%", ha="center", va="bottom", fontweight="bold")
        axes[1].set_ylim(0, 100)
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].set_title(f"Volume vs. Case Accuracy ({s['error_volumes']}/{s['n_units']} error vols)")

        # (3) Lorenz error concentration across volumes
        ax = axes[2]
        ax.plot(
            np.array(clustering["volume"]["lorenz_units"]) * 100,
            np.array(clustering["volume"]["lorenz_errors"]) * 100,
            lw=2.0, color="#d62728",
            label=f"Volumes (Gini={s['gini_error_concentration']:.2f}, top20%={s['top_20pct_units_error_share']*100:.0f}% err)",
        )
        ax.plot([0, 100], [0, 100], "k--", lw=1.0, alpha=0.6, label="Uniform")
        ax.set_xlabel("Cumulative % of Volumes (Sorted Ascending)")
        ax.set_ylabel("Cumulative % of Total Case Errors")
        ax.set_title("Case-Error Concentration Across Volumes")
        ax.legend(loc="upper left", fontsize=8)

    fig.suptitle(f"MARIO Task {task} — Per-Volume / Per-Patient Error Clustering", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "08_error_clustering.png"
    _save_png(fig, out_path)
    return out_path


def plot_task1_qualitative_errors(
    case_df: pd.DataFrame,
    probs_tta: np.ndarray,
    cases_order: np.ndarray,
    images_dir: Path,
    out_dir: Path,
    max_examples: int = 8,
) -> Path:
    """Render side-by-side B-scan pairs (t_i, t_{i+1}) + probability bars for top high-confidence Task 1 errors."""
    _configure_style()
    class_names = get_class_names(1)
    case_to_idx = {int(c): i for i, c in enumerate(cases_order)}

    errors = case_df[case_df["is_error"]].sort_values(
        by=["conf_tta", "predictive_entropy"], ascending=[False, True]
    )

    # Pick diverse top errors across major confusion pairs (at most 2 per (true, pred) pair, distinct patients/volumes)
    selected = []
    pair_counts: dict[tuple[int, int], int] = {}
    used_vols: set[str] = set()
    for _, row in errors.iterrows():
        pair = (int(row["label"]), int(row["pred_tta"]))
        vol_key = f"{row['LOCALIZER_at_ti']}_{row['LOCALIZER_at_ti+1']}"
        if pair_counts.get(pair, 0) >= 2 or vol_key in used_vols:
            continue
        selected.append(row)
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
        used_vols.add(vol_key)
        if len(selected) >= max_examples:
            break

    n_rows = len(selected)
    if n_rows == 0:
        raise ValueError("No Task 1 errors available to plot.")

    fig, axes = plt.subplots(n_rows, 3, figsize=(13.5, 2.75 * n_rows), gridspec_kw={"width_ratios": [1.0, 1.0, 0.95]})
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, row in enumerate(selected):
        c_id = int(row["case"])
        idx = case_to_idx[c_id]
        p_clean = probs_tta[idx, 0, :]
        p_mean = probs_tta[idx].mean(axis=0)
        p_std = probs_tta[idx].std(axis=0)

        img_t0 = np.array(Image.open(images_dir / str(row["image_at_ti"])).convert("L"))
        img_t1 = np.array(Image.open(images_dir / str(row["image_at_ti+1"])).convert("L"))

        axes[r, 0].imshow(img_t0, cmap="gray")
        axes[r, 0].axis("off")
        axes[r, 0].set_title(
            f"Case {c_id} | Visit t_i (Pat {row['id_patient']}, {row['side_eye']}, BScan {row['BScan']})",
            fontsize=8.5,
        )

        axes[r, 1].imshow(img_t1, cmap="gray")
        axes[r, 1].axis("off")
        axes[r, 1].set_title(
            f"Visit t_{{i+1}} (delta_t={int(row['delta_t'])}d) | True: {class_names[int(row['label'])]} -> Pred: {class_names[int(row['pred_tta'])]}",
            fontsize=8.5, color="#b2182b", fontweight="bold",
        )

        ax_b = axes[r, 2]
        y_pos = np.arange(4)
        ax_b.barh(y_pos - 0.18, p_clean, height=0.34, color="#ff7f0e", alpha=0.8, label="Clean")
        ax_b.barh(y_pos + 0.18, p_mean, xerr=p_std, height=0.34, color="#1f77b4", alpha=0.85, capsize=2, label="TTA ± std")
        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels([class_names[c] for c in range(4)], fontsize=8)
        ax_b.set_xlim(0, 1.05)
        ax_b.set_title(
            f"H={row['predictive_entropy']:.2f}, MI={row['epistemic_mi']:.3f}, Agr={row['tta_agreement']:.2f}",
            fontsize=8.5,
        )
        if r == 0:
            ax_b.legend(loc="lower right", fontsize=7.5)

    fig.suptitle("MARIO Task 1 — Top High-Confidence Misclassifications (Diverse Confusion Pairs)", fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_path = out_dir / "09_qualitative_errors.png"
    _save_png(fig, out_path)
    return out_path


def plot_task2_qualitative_errors(
    vol_df: pd.DataFrame,
    metadata_2d_df: pd.DataFrame,
    vol_localizers: np.ndarray,
    vol_probs_tta: np.ndarray,
    vol_att_clean: np.ndarray,
    images_dir: Path,
    out_dir: Path,
    max_examples: int = 6,
) -> Path:
    """Render top-3 MIL-attended B-scans, 25-slice attention curve, and prob bars for prominent Task 2 errors."""
    _configure_style()
    class_names = get_class_names(2)
    loc_to_idx = {str(loc): i for i, loc in enumerate(vol_localizers)}

    err_vols = vol_df[vol_df["error_rate"] > 0].sort_values(
        by=["conf_tta", "predictive_entropy"], ascending=[False, True]
    )

    # Select balanced prominent errors across true classes (2 Increased->Stable, 2 Reduced->Stable, 2 Stable->Reduced)
    selected = []
    quota = {2: 2, 0: 2, 1: 2}
    counts = {0: 0, 1: 0, 2: 0}
    for _, row in err_vols.iterrows():
        t_cls = int(row["true_label"])
        if counts.get(t_cls, 0) < quota.get(t_cls, 2):
            selected.append(row)
            counts[t_cls] = counts.get(t_cls, 0) + 1
        if len(selected) >= max_examples:
            break
    if len(selected) < max_examples:
        seen = {r["LOCALIZER"] for r in selected}
        for _, row in err_vols.iterrows():
            if row["LOCALIZER"] not in seen:
                selected.append(row)
                seen.add(row["LOCALIZER"])
            if len(selected) >= max_examples:
                break

    n_rows = len(selected)
    if n_rows == 0:
        raise ValueError("No Task 2 errors available to plot.")

    fig, axes = plt.subplots(
        n_rows, 5, figsize=(17.5, 2.85 * n_rows),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.15, 0.95]},
    )
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, row in enumerate(selected):
        loc = str(row["LOCALIZER"])
        v_idx = loc_to_idx[loc]
        att = vol_att_clean[v_idx]  # shape (25,)
        p_clean = vol_probs_tta[v_idx, 0, :]
        p_mean = vol_probs_tta[v_idx].mean(axis=0)
        p_std = vol_probs_tta[v_idx].std(axis=0)

        # Reconstruct exact 25-slice filename mapping matching Task 2 volume preprocessing
        sub_2d = metadata_2d_df[metadata_2d_df["LOCALIZER"] == loc].sort_values(by="BScan")
        fns = sub_2d["image"].tolist()
        bscans = sub_2d["BScan"].tolist()
        n_orig = len(fns)
        if n_orig < 25:
            add = 25 - n_orig
            add_s = add // 2
            add_e = add - add_s
            fns_25 = [fns[0]] * add_s + fns + [fns[-1]] * add_e
            bs_25 = [bscans[0]] * add_s + bscans + [bscans[-1]] * add_e
        elif n_orig > 25:
            rem = n_orig - 25
            rem_s = rem // 2
            rem_e = rem - rem_s
            fns_25 = fns[rem_s:-rem_e] if rem_e > 0 else fns[rem_s:]
            bs_25 = bscans[rem_s:-rem_e] if rem_e > 0 else bscans[rem_s:]
        else:
            fns_25 = fns
            bs_25 = bscans

        top3_idx = np.argsort(att)[::-1][:3]
        for k, s_idx in enumerate(top3_idx):
            img = np.array(Image.open(images_dir / fns_25[s_idx]).convert("L"))
            axes[r, k].imshow(img, cmap="gray")
            axes[r, k].axis("off")
            axes[r, k].set_title(
                f"Top-{k + 1} Att (s={s_idx + 1}/25, BScan={bs_25[s_idx]}, w={att[s_idx]:.2f})",
                fontsize=8,
            )

        # MIL attention weight profile
        ax_att = axes[r, 3]
        xs = np.arange(1, len(att) + 1)
        ax_att.plot(xs, att, color="#3182bd", lw=1.6, marker="o", ms=3)
        ax_att.scatter(top3_idx + 1, att[top3_idx], color="#d62728", s=28, zorder=5)
        ax_att.set_xlabel("25-Slice Index", fontsize=8)
        ax_att.set_ylabel("MIL Weight", fontsize=8)
        ax_att.set_title(
            f"{loc.replace('.png', '')} (orig={n_orig}sl) | True:{class_names[int(row['true_label'])]}->Pred:{class_names[int(row['pred_tta'])]}",
            fontsize=8, color="#b2182b", fontweight="bold",
        )

        # Probability bar chart
        ax_b = axes[r, 4]
        y_pos = np.arange(3)
        ax_b.barh(y_pos - 0.18, p_clean, height=0.34, color="#ff7f0e", alpha=0.8, label="Clean")
        ax_b.barh(y_pos + 0.18, p_mean, xerr=p_std, height=0.34, color="#1f77b4", alpha=0.85, capsize=2, label="TTA ± std")
        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels([class_names[c] for c in range(3)], fontsize=8)
        ax_b.set_xlim(0, 1.05)
        ax_b.set_title(f"H={row['predictive_entropy']:.2f}, MI={row['epistemic_mi']:.3f}", fontsize=8)
        if r == 0:
            ax_b.legend(loc="lower right", fontsize=7.5)

    fig.suptitle("MARIO Task 2 — Prominent Volume Misclassifications & MIL Slice Attention Profiles", fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = out_dir / "09_qualitative_errors.png"
    _save_png(fig, out_path)
    return out_path
