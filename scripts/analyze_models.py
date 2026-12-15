#!/usr/bin/env python3
"""Model-agnostic probability, calibration, TTA uncertainty, and error-analysis CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.calibration import compute_calibration_metrics
from src.analysis.diagnostics import (
    compute_clustering_analysis,
    compute_confusion_pair_profiles,
    compute_metadata_stratification,
    compute_per_class_metrics,
    extract_prominent_errors,
)
from src.analysis.plots import (
    plot_calibration_reliability,
    plot_confusion_and_uncertainty,
    plot_error_clustering,
    plot_metadata_stratification,
    plot_probability_distributions,
    plot_roc_pr_curves,
    plot_selective_classification,
    plot_task1_qualitative_errors,
    plot_task2_qualitative_errors,
    plot_uncertainty_decomposition,
)
from src.analysis.uncertainty import (
    compute_case_uncertainty_metrics,
    compute_error_detection_metrics,
    compute_selective_classification,
    summarize_uncertainty_by_correctness,
)
from src.common.config import load_yaml_config
from src.common.metrics import evaluate_predictions_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze saved TTA inference artifacts and generate JSON/CSV tables and PNG figures."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to task TTA analysis YAML config.")
    parser.add_argument("--metadata-csv", type=Path, default=None, help="2D case-level metadata CSV.")
    parser.add_argument("--images-dir", type=Path, default=None, help="Directory with raw 2D B-scan PNGs.")
    parser.add_argument("--tta-dir", type=Path, default=None, help="Directory with saved TTA inference outputs.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to write analysis tables & PNGs.")
    return parser.parse_args()


def _compact_cal_summary(cal: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in cal.items()
        if k not in ("reliability_bins_uniform", "reliability_bins_adaptive", "classwise_reliability_bins")
    }


def analyze_single_task(
    task: int,
    cfg: dict[str, Any],
    metadata_csv: Path,
    images_dir: Path,
    tta_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    tables_dir = output_dir / "tables"
    figs_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    analysis_cfg = cfg.get("analysis", {})
    n_bins = int(analysis_cfg.get("n_bins", 15))
    top_k_errors = int(analysis_cfg.get("top_k_errors", 50))
    top_k_per_class = int(analysis_cfg.get("top_k_per_class", 15))
    qual_examples = int(analysis_cfg.get("qualitative_examples", 8 if task == 1 else 6))

    meta_df = pd.read_csv(metadata_csv)
    raw = np.load(tta_dir / f"task{task}_tta_raw.npz", allow_pickle=True)
    tta_csv_df = pd.read_csv(tta_dir / f"task{task}_tta_predictions.csv")

    cases_order = raw["cases"].astype(np.int64)
    probs_tta = raw["probs_tta"].astype(np.float64)        # (N, T, C)
    probs_clean = raw["probs_clean"].astype(np.float64)    # (N, C)
    probs_tta_mean = raw["probs_tta_mean"].astype(np.float64)
    n_classes = probs_clean.shape[1]

    # Align metadata strictly 1-to-1 with cases_order
    case_df = pd.merge(
        pd.DataFrame({"case": cases_order}),
        meta_df,
        on="case",
        how="inner",
        validate="one_to_one",
    )
    if len(case_df) != len(cases_order):
        raise ValueError(f"Case alignment mismatch: {len(case_df)} merged vs {len(cases_order)} in NPZ.")
    case_df = pd.merge(case_df, tta_csv_df, on="case", how="inner", validate="one_to_one")
    case_df["label"] = case_df["label"].astype(int)
    case_df["is_error_clean"] = case_df["label"] != case_df["pred_clean"]
    case_df["is_error"] = case_df["label"] != case_df["pred_tta"]

    y_true = case_df["label"].values
    unc = compute_case_uncertainty_metrics(probs_tta)
    y_pred_clean = unc["pred_clean"]
    y_pred_tta = unc["pred_tta"]

    # 1. Headline MARIO metrics (Clean vs TTA)
    mario_clean = evaluate_predictions_df(
        meta_df, pd.DataFrame({"case": cases_order, "prediction": y_pred_clean}), task=task, include_confusion_matrix=True
    )
    mario_tta = evaluate_predictions_df(
        meta_df, pd.DataFrame({"case": cases_order, "prediction": y_pred_tta}), task=task, include_confusion_matrix=True
    )
    pred_flip_clean_to_tta = float((y_pred_clean != y_pred_tta).mean())

    # 2. Calibration diagnostics (Clean vs TTA)
    cal_clean = compute_calibration_metrics(y_true, probs_clean, n_bins=n_bins)
    cal_tta = compute_calibration_metrics(y_true, probs_tta_mean, n_bins=n_bins)

    # 3. Per-class separability, calibration, and uncertainty
    per_class_clean_df = compute_per_class_metrics(y_true, probs_clean, unc, task=task, cal_metrics=cal_clean)
    per_class_tta_df = compute_per_class_metrics(y_true, probs_tta_mean, unc, task=task, cal_metrics=cal_tta)
    per_class_clean_df.to_csv(tables_dir / "per_class_metrics_clean.csv", index=False)
    per_class_tta_df.to_csv(tables_dir / "per_class_metrics_tta.csv", index=False)

    # 4. Uncertainty summary, error detection, selective classification
    unc_by_corr = summarize_uncertainty_by_correctness(y_true, y_pred_tta, unc)
    error_det = compute_error_detection_metrics(y_true, y_pred_tta, unc)
    selective = compute_selective_classification(y_true, y_pred_tta, unc, task=task)

    sel_frames = []
    for sig_name, rows in selective["curves"].items():
        df_s = pd.DataFrame(rows)
        df_s.insert(0, "signal", sig_name)
        sel_frames.append(df_s)
    pd.concat(sel_frames, ignore_index=True).to_csv(tables_dir / "selective_classification_curves.csv", index=False)

    # 5. Confusion-pair profiles & ranked prominent errors
    conf_pairs_df = compute_confusion_pair_profiles(y_true, y_pred_tta, probs_tta_mean, unc, task=task)
    conf_pairs_df.to_csv(tables_dir / "confusion_pair_profiles.csv", index=False)

    prominent = extract_prominent_errors(case_df, top_k_overall=top_k_errors, top_k_per_class=top_k_per_class)
    for name, df_p in prominent.items():
        df_p.to_csv(tables_dir / f"{name}.csv", index=False)

    # 6. Clinical metadata stratification
    prob_cols = [f"prob_tta_c{c}" for c in range(n_classes)]
    strat_case_df, strat_case_tests = compute_metadata_stratification(case_df, prob_cols, task=task, granularity="case")
    strat_case_df.to_csv(tables_dir / "metadata_stratification_case.csv", index=False)

    strat_vol_tests: dict[str, Any] = {}
    if task == 2:
        vol_meta_df = (
            case_df.groupby("LOCALIZER", as_index=False)
            .first()
        )
        strat_vol_df, strat_vol_tests = compute_metadata_stratification(
            vol_meta_df, prob_cols, task=2, granularity="volume"
        )
        strat_vol_df.to_csv(tables_dir / "metadata_stratification_volume.csv", index=False)

    # 7. Per-volume & per-patient error clustering
    clustering = compute_clustering_analysis(case_df, task=task)
    if task == 1:
        clustering["volume_pair"]["table"].to_csv(tables_dir / "clustering_volume_pairs.csv", index=False)
        clustering["patient"]["table"].to_csv(tables_dir / "clustering_patients.csv", index=False)
    else:
        clustering["volume"]["table"].to_csv(tables_dir / "clustering_volumes.csv", index=False)
        clustering["volume"]["by_slice_count"].to_csv(tables_dir / "clustering_by_slice_count.csv", index=False)

    # 8. Generate PNG-only publication figures (300 DPI)
    fig_paths: list[str] = []
    fig_paths.append(str(plot_probability_distributions(y_true, probs_tta_mean, unc, task=task, out_dir=figs_dir).name))
    fig_paths.append(str(plot_roc_pr_curves(y_true, probs_clean, probs_tta_mean, task=task, out_dir=figs_dir).name))
    fig_paths.append(str(plot_calibration_reliability(cal_clean, cal_tta, task=task, out_dir=figs_dir).name))
    fig_paths.append(str(plot_confusion_and_uncertainty(y_true, y_pred_tta, unc, task=task, out_dir=figs_dir).name))
    fig_paths.append(str(plot_uncertainty_decomposition(y_true, y_pred_tta, unc, unc_by_corr, task=task, out_dir=figs_dir).name))
    fig_paths.append(str(plot_selective_classification(y_true, y_pred_tta, unc, selective, error_det, task=task, out_dir=figs_dir).name))
    fig_paths.append(str(plot_metadata_stratification(strat_case_df, strat_case_tests, task=task, out_dir=figs_dir).name))
    fig_paths.append(str(plot_error_clustering(clustering, task=task, out_dir=figs_dir).name))

    if task == 1:
        fig_paths.append(
            str(
                plot_task1_qualitative_errors(
                    case_df=case_df,
                    probs_tta=probs_tta,
                    cases_order=cases_order,
                    images_dir=images_dir,
                    out_dir=figs_dir,
                    max_examples=qual_examples,
                ).name
            )
        )
    else:
        fig_paths.append(
            str(
                plot_task2_qualitative_errors(
                    vol_df=clustering["volume"]["table"],
                    metadata_2d_df=meta_df,
                    vol_localizers=raw["volume_localizers"],
                    vol_probs_tta=raw["volume_probs_tta"].astype(np.float64),
                    vol_att_clean=raw["volume_attention_clean"].astype(np.float64),
                    images_dir=images_dir,
                    out_dir=figs_dir,
                    max_examples=qual_examples,
                ).name
            )
        )

    # 9. Assemble structured summary JSON
    clustering_summary = (
        {
            "volume_pair": clustering["volume_pair"]["summary"],
            "patient": clustering["patient"]["summary"],
        }
        if task == 1
        else {"volume": clustering["volume"]["summary"]}
    )

    summary = {
        "task": task,
        "n_cases": int(len(case_df)),
        "n_tta_passes": int(probs_tta.shape[1]),
        "clean_vs_tta_prediction_change_rate": pred_flip_clean_to_tta,
        "mario_metrics_clean": mario_clean,
        "mario_metrics_tta": mario_tta,
        "calibration_clean": _compact_cal_summary(cal_clean),
        "calibration_tta": _compact_cal_summary(cal_tta),
        "per_class_summary_tta": per_class_tta_df.to_dict(orient="records"),
        "uncertainty_by_correctness": unc_by_corr,
        "error_detection": error_det,
        "selective_classification_aurc": selective["aurc_summary"],
        "metadata_stratification_tests_case": strat_case_tests,
        "metadata_stratification_tests_volume": strat_vol_tests if task == 2 else None,
        "clustering_summary": clustering_summary,
        "figures_png": fig_paths,
    }

    summary_path = output_dir / f"task{task}_analysis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[INFO] Completed Task {task} analysis -> {summary_path} ({len(fig_paths)} PNG figures)")
    return summary


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    task = int(cfg["task"])
    paths = cfg.get("paths", {})

    metadata_csv = Path(args.metadata_csv or paths["metadata_csv"])
    images_dir = Path(args.images_dir or paths["images_dir"])
    tta_dir = Path(args.tta_dir or paths["tta_output_dir"])
    output_dir = Path(args.output_dir or paths["analysis_output_dir"])

    analyze_single_task(
        task=task,
        cfg=cfg,
        metadata_csv=metadata_csv,
        images_dir=images_dir,
        tta_dir=tta_dir,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
