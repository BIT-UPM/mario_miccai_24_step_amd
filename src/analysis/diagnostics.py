"""Per-class separability, confusion-pair profiles, prominent errors, metadata stratification, and clustering."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from ..common.metrics import TASK1_CLASS_NAMES, TASK2_CLASS_NAMES, compute_task_metrics
from .calibration import compute_calibration_metrics


def get_class_names(task: int) -> dict[int, str]:
    return TASK1_CLASS_NAMES if task == 1 else TASK2_CLASS_NAMES


def compute_per_class_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    uncertainty_dict: dict[str, np.ndarray],
    task: int,
    cal_metrics: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute comprehensive per-class discrimination, probability, calibration, and uncertainty table."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = probs.argmax(axis=1)
    class_names = get_class_names(task)
    labels = sorted(class_names.keys())

    if cal_metrics is None:
        cal_metrics = compute_calibration_metrics(y_true, probs)

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = cm.sum()

    rows: list[dict[str, Any]] = []
    for idx, c in enumerate(labels):
        mask_pos = y_true == c
        mask_neg = ~mask_pos
        pred_count = int((y_pred == c).sum())
        tp = float(cm[idx, idx])
        fp = float(cm[:, idx].sum() - tp)
        fn = float(cm[idx, :].sum() - tp)
        tn = float(total - (tp + fp + fn))
        spec = tn / (tn + fp + 1e-6)

        y_bin = mask_pos.astype(np.int64)
        p_c = probs[:, c]
        roc_auc = float(roc_auc_score(y_bin, p_c)) if 0 < y_bin.sum() < len(y_bin) else float("nan")
        pr_auc = float(average_precision_score(y_bin, p_c)) if y_bin.sum() > 0 else float("nan")

        mean_p_pos = float(p_c[mask_pos].mean()) if mask_pos.any() else float("nan")
        mean_p_neg = float(p_c[mask_neg].mean()) if mask_neg.any() else float("nan")

        rows.append(
            {
                "class_id": c,
                "class_name": class_names[c],
                "support": int(support[idx]),
                "support_pct": float(support[idx] / len(y_true)),
                "predicted_count": pred_count,
                "predicted_pct": float(pred_count / len(y_true)),
                "precision": float(prec[idx]),
                "recall": float(rec[idx]),
                "f1": float(f1[idx]),
                "specificity": float(spec),
                "ovr_roc_auc": roc_auc,
                "ovr_pr_auc": pr_auc,
                "mean_prob_when_true": mean_p_pos,
                "mean_prob_when_false": mean_p_neg,
                "prob_separability_gap": mean_p_pos - mean_p_neg,
                "classwise_ece": float(cal_metrics["classwise_ece_per_class"][str(c)]),
                "classwise_brier": float(cal_metrics["brier_per_class"][str(c)]),
                "mean_conf_tta": float(uncertainty_dict["conf_tta"][mask_pos].mean()),
                "mean_margin_tta": float(uncertainty_dict["margin_tta"][mask_pos].mean()),
                "mean_predictive_entropy": float(uncertainty_dict["predictive_entropy"][mask_pos].mean()),
                "mean_aleatoric_entropy": float(uncertainty_dict["aleatoric_entropy"][mask_pos].mean()),
                "mean_epistemic_mi": float(uncertainty_dict["epistemic_mi"][mask_pos].mean()),
                "mean_pred_std": float(uncertainty_dict["pred_class_std"][mask_pos].mean()),
                "mean_tta_agreement": float(uncertainty_dict["tta_agreement"][mask_pos].mean()),
            }
        )

    return pd.DataFrame(rows)


def compute_confusion_pair_profiles(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs_tta_mean: np.ndarray,
    uncertainty_dict: dict[str, np.ndarray],
    task: int,
) -> pd.DataFrame:
    """Profile every non-empty ``(true_class, pred_class)`` cell with probability and uncertainty stats."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    class_names = get_class_names(task)
    total_errors = int((y_true != y_pred).sum())

    rows: list[dict[str, Any]] = []
    for t_cls, t_name in class_names.items():
        t_total = int((y_true == t_cls).sum())
        for p_cls, p_name in class_names.items():
            mask = (y_true == t_cls) & (y_pred == p_cls)
            count = int(mask.sum())
            if count == 0:
                continue
            is_error = t_cls != p_cls
            rows.append(
                {
                    "true_class": t_cls,
                    "true_name": t_name,
                    "pred_class": p_cls,
                    "pred_name": p_name,
                    "is_error": is_error,
                    "count": count,
                    "pct_of_true_class": float(count / max(1, t_total)),
                    "pct_of_all_errors": float(count / max(1, total_errors)) if is_error else 0.0,
                    "mean_prob_true_class": float(probs_tta_mean[mask, t_cls].mean()),
                    "mean_prob_pred_class": float(probs_tta_mean[mask, p_cls].mean()),
                    "mean_conf_clean": float(uncertainty_dict["conf_clean"][mask].mean()),
                    "mean_conf_tta": float(uncertainty_dict["conf_tta"][mask].mean()),
                    "mean_margin_tta": float(uncertainty_dict["margin_tta"][mask].mean()),
                    "mean_predictive_entropy": float(uncertainty_dict["predictive_entropy"][mask].mean()),
                    "mean_aleatoric_entropy": float(uncertainty_dict["aleatoric_entropy"][mask].mean()),
                    "mean_epistemic_mi": float(uncertainty_dict["epistemic_mi"][mask].mean()),
                    "mean_tta_agreement": float(uncertainty_dict["tta_agreement"][mask].mean()),
                }
            )

    df = pd.DataFrame(rows)
    return df.sort_values(by=["is_error", "count"], ascending=[False, False]).reset_index(drop=True)


def extract_prominent_errors(
    case_df: pd.DataFrame,
    top_k_overall: int = 50,
    top_k_per_class: int = 15,
) -> dict[str, pd.DataFrame]:
    """Extract ranked highest-confidence errors and highest-uncertainty cases."""
    errors_df = case_df[case_df["is_error"]].copy()
    highest_conf_errors = errors_df.sort_values(
        by=["conf_tta", "predictive_entropy"], ascending=[False, True]
    ).head(top_k_overall)

    per_class_frames = []
    for _, grp in errors_df.groupby("label", sort=True):
        per_class_frames.append(
            grp.sort_values(by=["conf_tta", "predictive_entropy"], ascending=[False, True]).head(top_k_per_class)
        )
    highest_conf_per_class = pd.concat(per_class_frames, ignore_index=True) if per_class_frames else errors_df.head(0)

    highest_uncertainty_all = case_df.sort_values(
        by=["predictive_entropy", "epistemic_mi"], ascending=[False, False]
    ).head(top_k_overall)

    highest_epistemic_all = case_df.sort_values(
        by=["epistemic_mi", "predictive_entropy"], ascending=[False, False]
    ).head(top_k_overall)

    return {
        "highest_conf_errors": highest_conf_errors.reset_index(drop=True),
        "highest_conf_errors_per_class": highest_conf_per_class.reset_index(drop=True),
        "highest_uncertainty_cases": highest_uncertainty_all.reset_index(drop=True),
        "highest_epistemic_cases": highest_epistemic_all.reset_index(drop=True),
    }


def _add_clinical_bins(df: pd.DataFrame, task: int) -> pd.DataFrame:
    out = df.copy()
    age_col = "age_at_ti" if task == 1 else "age"
    if age_col in out.columns:
        out["age_group"] = pd.cut(
            out[age_col],
            bins=[0, 70, 78, 84, 120],
            labels=["<=70", "71-78", "79-84", ">=85"],
            include_lowest=True,
        ).astype(str)

    visit_col = "num_current_visit_at_i" if task == 1 else "num_current_visit"
    if visit_col in out.columns:
        out["visit_group"] = pd.cut(
            out[visit_col],
            bins=[0, 1, 3, 6, 100],
            labels=["1", "2-3", "4-6", ">=7"],
            include_lowest=True,
        ).astype(str)

    if task == 1 and "delta_t" in out.columns:
        out["delta_t_group"] = pd.cut(
            out["delta_t"],
            bins=[0, 35, 60, 90, 10000],
            labels=["<=35d", "36-60d", "61-90d", ">90d"],
            include_lowest=True,
        ).astype(str)

    if task == 1 and "BScan" in out.columns and "LOCALIZER_at_ti" in out.columns:
        # Relative normalized slice position inside volume in [0, 1]
        vol_min = out.groupby("LOCALIZER_at_ti")["BScan"].transform("min")
        vol_max = out.groupby("LOCALIZER_at_ti")["BScan"].transform("max")
        rel_pos = (out["BScan"] - vol_min) / np.maximum(1, vol_max - vol_min)
        out["bscan_region"] = pd.cut(
            rel_pos,
            bins=[-0.01, 0.25, 0.75, 1.01],
            labels=["Lower periphery", "Central macula", "Upper periphery"],
        ).astype(str)

    return out


def compute_metadata_stratification(
    df: pd.DataFrame,
    probs_cols: list[str],
    task: int,
    granularity: str = "case",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stratify accuracy, MARIO metrics, ECE, confidence, and uncertainty across clinical variables."""
    work_df = _add_clinical_bins(df, task=task)

    candidate_cols = ["sex", "side_eye", "age_group", "visit_group"]
    if task == 1 and granularity == "case":
        candidate_cols.extend(["delta_t_group", "bscan_region"])
    elif task == 1:
        candidate_cols.append("delta_t_group")

    rows: list[dict[str, Any]] = []
    tests: dict[str, Any] = {}

    for col in candidate_cols:
        if col not in work_df.columns:
            continue
        sub_valid = work_df.dropna(subset=[col])
        groups = []
        contingency = []
        entropy_groups = []

        for stratum, grp in sub_valid.groupby(col, sort=True):
            if len(grp) == 0:
                continue
            y_t = grp["label"].astype(int).values
            y_p = grp["pred_tta"].astype(int).values
            probs = grp[probs_cols].values.astype(np.float64)

            m = compute_task_metrics(y_t, y_p, task=task, include_confusion_matrix=False)
            cal = compute_calibration_metrics(y_t, probs, n_bins=10)

            n_err = int((y_t != y_p).sum())
            n_corr = int(len(grp) - n_err)
            contingency.append([n_corr, n_err])
            entropy_groups.append(grp["predictive_entropy"].values)
            groups.append(str(stratum))

            row: dict[str, Any] = {
                "granularity": granularity,
                "variable": col,
                "stratum": str(stratum),
                "n": int(len(grp)),
                "accuracy": float(n_corr / len(grp)),
                "error_rate": float(n_err / len(grp)),
                "F1_score": float(m["F1_score"]),
                "Rk-correlation": float(m["Rk-correlation"]),
                "Specificity": float(m["Specificity"]),
                "Mean_metric": float(m["Mean_metric"]),
                "ece": float(cal["ece"]),
                "brier_score": float(cal["brier_score"]),
                "mean_conf_tta": float(grp["conf_tta"].mean()),
                "mean_predictive_entropy": float(grp["predictive_entropy"].mean()),
                "mean_epistemic_mi": float(grp["epistemic_mi"].mean()),
                "mean_tta_agreement": float(grp["tta_agreement"].mean()),
            }
            if task == 2:
                row["Quadratic-weighted_Kappa"] = float(m["Quadratic-weighted_Kappa"])
            rows.append(row)

        # Statistical tests across strata (chi-square on error rates, Kruskal-Wallis on entropy)
        chi2_p = float("nan")
        kw_p = float("nan")
        if len(contingency) >= 2:
            arr = np.asarray(contingency)
            if arr.sum(axis=0).min() > 0:
                _, chi2_p, _, _ = chi2_contingency(arr)
            non_empty_ent = [g for g in entropy_groups if len(g) > 0]
            if len(non_empty_ent) >= 2 and any(np.std(g) > 0 for g in non_empty_ent):
                _, kw_p = kruskal(*non_empty_ent)

        tests[col] = {
            "n_strata": len(groups),
            "error_rate_chi2_p": float(chi2_p),
            "entropy_kruskal_p": float(kw_p),
        }

    return pd.DataFrame(rows), tests


def _gini_and_lorenz(error_counts: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float, float]:
    """Compute Gini coefficient, Lorenz curve (cum_units, cum_errors), and top-10%/20% concentration."""
    counts = np.sort(np.asarray(error_counts, dtype=np.float64))  # ascending
    n = len(counts)
    total = counts.sum()
    if n == 0 or total == 0:
        return 0.0, np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.0, 0.0

    cum_units = np.concatenate([[0.0], np.arange(1, n + 1) / n])
    cum_errors = np.concatenate([[0.0], np.cumsum(counts) / total])
    # Area under Lorenz curve -> Gini = 1 - 2 * area
    area = float(np.trapz(cum_errors, cum_units))
    gini = float(1.0 - 2.0 * area)

    # Worst 10% and 20% units (highest error counts)
    desc = counts[::-1]
    k10 = max(1, int(np.ceil(0.10 * n)))
    k20 = max(1, int(np.ceil(0.20 * n)))
    top10_share = float(desc[:k10].sum() / total)
    top20_share = float(desc[:k20].sum() / total)

    return gini, cum_units, cum_errors, top10_share, top20_share


def compute_clustering_analysis(
    case_df: pd.DataFrame,
    task: int,
) -> dict[str, Any]:
    """Analyze error concentration across volumes (and patients for Task 1)."""
    results: dict[str, Any] = {}

    if task == 1:
        # 1) Volume-pair level clustering
        vol_df = (
            case_df.groupby(["id_patient", "side_eye", "LOCALIZER_at_ti", "LOCALIZER_at_ti+1"], as_index=False)
            .agg(
                n_cases=("case", "count"),
                n_errors=("is_error", "sum"),
                error_rate=("is_error", "mean"),
                mean_conf_tta=("conf_tta", "mean"),
                mean_predictive_entropy=("predictive_entropy", "mean"),
                mean_epistemic_mi=("epistemic_mi", "mean"),
            )
            .sort_values(by=["n_errors", "error_rate"], ascending=[False, False])
            .reset_index(drop=True)
        )
        gini_v, cu_v, ce_v, t10_v, t20_v = _gini_and_lorenz(vol_df["n_errors"].values)
        results["volume_pair"] = {
            "table": vol_df,
            "summary": {
                "n_units": int(len(vol_df)),
                "zero_error_units": int((vol_df["n_errors"] == 0).sum()),
                "zero_error_pct": float((vol_df["n_errors"] == 0).mean()),
                "mean_unit_error_rate": float(vol_df["error_rate"].mean()),
                "median_unit_error_rate": float(vol_df["error_rate"].median()),
                "iqr_unit_error_rate": float(
                    np.percentile(vol_df["error_rate"], 75) - np.percentile(vol_df["error_rate"], 25)
                ),
                "gini_error_concentration": gini_v,
                "top_10pct_units_error_share": t10_v,
                "top_20pct_units_error_share": t20_v,
            },
            "lorenz_units": cu_v.tolist(),
            "lorenz_errors": ce_v.tolist(),
        }

        # 2) Patient-level clustering
        pat_df = (
            case_df.groupby("id_patient", as_index=False)
            .agg(
                n_volumes=("LOCALIZER_at_ti", "nunique"),
                n_cases=("case", "count"),
                n_errors=("is_error", "sum"),
                error_rate=("is_error", "mean"),
                mean_conf_tta=("conf_tta", "mean"),
                mean_predictive_entropy=("predictive_entropy", "mean"),
                mean_epistemic_mi=("epistemic_mi", "mean"),
            )
            .sort_values(by=["n_errors", "error_rate"], ascending=[False, False])
            .reset_index(drop=True)
        )
        gini_p, cu_p, ce_p, t10_p, t20_p = _gini_and_lorenz(pat_df["n_errors"].values)
        results["patient"] = {
            "table": pat_df,
            "summary": {
                "n_units": int(len(pat_df)),
                "zero_error_units": int((pat_df["n_errors"] == 0).sum()),
                "zero_error_pct": float((pat_df["n_errors"] == 0).mean()),
                "mean_unit_error_rate": float(pat_df["error_rate"].mean()),
                "median_unit_error_rate": float(pat_df["error_rate"].median()),
                "iqr_unit_error_rate": float(
                    np.percentile(pat_df["error_rate"], 75) - np.percentile(pat_df["error_rate"], 25)
                ),
                "gini_error_concentration": gini_p,
                "top_10pct_units_error_share": t10_p,
                "top_20pct_units_error_share": t20_p,
            },
            "lorenz_units": cu_p.tolist(),
            "lorenz_errors": ce_p.tolist(),
        }
    else:
        # Task 2: Volume-level (LOCALIZER) clustering (note id_patient is not in test CSV)
        vol_df = (
            case_df.groupby("LOCALIZER", as_index=False)
            .agg(
                side_eye=("side_eye", "first"),
                sex=("sex", "first"),
                age=("age", "first"),
                num_current_visit=("num_current_visit", "first"),
                true_label=("label", "first"),
                pred_clean=("pred_clean", "first"),
                pred_tta=("pred_tta", "first"),
                n_cases=("case", "count"),
                n_errors=("is_error", "sum"),
                error_rate=("is_error", "mean"),
                conf_tta=("conf_tta", "first"),
                predictive_entropy=("predictive_entropy", "first"),
                epistemic_mi=("epistemic_mi", "first"),
            )
            .sort_values(by=["n_errors", "conf_tta"], ascending=[False, False])
            .reset_index(drop=True)
        )
        gini_v, cu_v, ce_v, t10_v, t20_v = _gini_and_lorenz(vol_df["n_errors"].values)

        # Error rate stratified by original volume slice count (e.g. 19 vs 25 vs 37 vs 49 vs 61)
        by_len = (
            vol_df.groupby("n_cases", as_index=False)
            .agg(
                n_volumes=("LOCALIZER", "count"),
                n_error_volumes=("error_rate", "sum"),
                volume_error_rate=("error_rate", "mean"),
                total_cases=("n_cases", "sum"),
                total_case_errors=("n_errors", "sum"),
                mean_entropy=("predictive_entropy", "mean"),
            )
            .sort_values(by="n_cases")
        )

        results["volume"] = {
            "table": vol_df,
            "by_slice_count": by_len,
            "summary": {
                "n_units": int(len(vol_df)),
                "zero_error_units": int((vol_df["n_errors"] == 0).sum()),
                "zero_error_pct": float((vol_df["n_errors"] == 0).mean()),
                "error_volumes": int((vol_df["n_errors"] > 0).sum()),
                "volume_level_accuracy": float(1.0 - vol_df["error_rate"].mean()),
                "case_level_accuracy": float(1.0 - case_df["is_error"].mean()),
                "gini_error_concentration": gini_v,
                "top_10pct_units_error_share": t10_v,
                "top_20pct_units_error_share": t20_v,
            },
            "lorenz_units": cu_v.tolist(),
            "lorenz_errors": ce_v.tolist(),
        }

    return results
