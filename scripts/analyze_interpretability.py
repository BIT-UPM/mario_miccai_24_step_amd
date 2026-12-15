#!/usr/bin/env python3
"""Model-agnostic quantitative analysis & 300 DPI PNG visualization CLI for Level A & Level B interpretability."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.config import load_yaml_config
from src.interpretability.anatomical import compute_retina_attention_metrics
from src.interpretability.level_a import analyze_task1_level_a, analyze_task2_level_a
from src.interpretability.plots import (
    _reconstruct_task2_25_slices,
    plot_retina_concentration,
    plot_task1_level_a_by_class,
    plot_task1_level_a_overview,
    plot_task1_level_b_correct,
    plot_task1_level_b_errors,
    plot_task2_level_a_overview,
    plot_task2_level_b_correct,
    plot_task2_level_b_errors,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze saved Level A & Level B interpretability artifacts and write tables + 300 DPI PNGs."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to interpretability YAML config.")
    parser.add_argument("--metadata-csv", type=Path, default=None, help="2D case-level metadata CSV.")
    parser.add_argument("--images-dir", type=Path, default=None, help="Directory with raw 2D B-scan PNGs.")
    parser.add_argument("--tta-dir", type=Path, default=None, help="Directory with saved TTA outputs.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Interpretability root directory (containing raw/).")
    return parser.parse_args()


def _compute_task1_retina_table(
    curated_df: pd.DataFrame,
    maps_t0_pred: np.ndarray,
    maps_t1_pred: np.ndarray,
    maps_t0_true: np.ndarray,
    maps_t1_true: np.ndarray,
    images_dir: Path,
) -> pd.DataFrame:
    rows = []
    for idx, row in curated_df.iterrows():
        c_id = int(row["case"])
        archetype = str(row["archetype"])
        img0 = np.array(Image.open(images_dir / str(row["image_at_ti"])).convert("L"))
        img1 = np.array(Image.open(images_dir / str(row["image_at_ti+1"])).convert("L"))

        targets = [("pred", maps_t0_pred[idx], maps_t1_pred[idx])]
        if archetype == "high_conf_error":
            targets.append(("true", maps_t0_true[idx], maps_t1_true[idx]))

        for t_type, m0, m1 in targets:
            for visit, img, hmap in (("t0", img0, m0), ("t1", img1, m1)):
                met = compute_retina_attention_metrics(img, hmap)
                rows.append(
                    {
                        "case": c_id,
                        "archetype": archetype,
                        "selection_group": str(row["selection_group"]),
                        "true_label": int(row["label"]),
                        "pred_label": int(row["pred_rollout_check"]),
                        "target_type": t_type,
                        "visit": visit,
                        **met,
                    }
                )
    return pd.DataFrame(rows)


def _compute_task2_retina_table(
    curated_df: pd.DataFrame,
    maps_pred: np.ndarray,
    maps_true: np.ndarray,
    mil_att: np.ndarray,
    metadata_df: pd.DataFrame,
    images_dir: Path,
) -> pd.DataFrame:
    rows = []
    for idx, row in curated_df.iterrows():
        loc = str(row["LOCALIZER"])
        archetype = str(row["archetype"])
        att = mil_att[idx]
        fns_25, bs_25 = _reconstruct_task2_25_slices(metadata_df, loc)
        top3 = np.argsort(att)[::-1][:3]

        targets = [("pred", maps_pred[idx])]
        if archetype == "high_conf_error":
            targets.append(("true", maps_true[idx]))

        for t_type, vol_maps in targets:
            for rank, s_idx in enumerate(top3, start=1):
                img = np.array(Image.open(images_dir / fns_25[s_idx]).convert("L"))
                met = compute_retina_attention_metrics(img, vol_maps[s_idx])
                rows.append(
                    {
                        "LOCALIZER": loc,
                        "archetype": archetype,
                        "selection_group": str(row["selection_group"]),
                        "true_label": int(row["label"]),
                        "pred_label": int(row["pred_rollout_check"]),
                        "target_type": t_type,
                        "slice_rank": rank,
                        "slice_idx_25": int(s_idx),
                        "BScan": int(bs_25[s_idx]),
                        "mil_weight": float(att[s_idx]),
                        **met,
                    }
                )
    return pd.DataFrame(rows)


def _summarize_retina_table(retina_df: pd.DataFrame) -> dict[str, Any]:
    valid = retina_df.dropna(subset=["retina_attention_share"])
    summary: dict[str, Any] = {}
    for (arch, ttype), grp in valid.groupby(["archetype", "target_type"]):
        key = f"{arch}__{ttype}"
        summary[key] = {
            "n_maps": int(len(grp)),
            "mean_retina_attention_share": float(grp["retina_attention_share"].mean()),
            "median_retina_attention_share": float(grp["retina_attention_share"].median()),
            "mean_retina_area_fraction": float(grp["retina_area_fraction"].mean()),
            "mean_retina_enrichment_ratio": float(grp["retina_enrichment_ratio"].mean()),
            "median_retina_enrichment_ratio": float(grp["retina_enrichment_ratio"].median()),
            "mean_border_artifact_share": float(grp["border_artifact_share"].mean()),
        }
    return summary


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    task = int(cfg["task"])
    paths = cfg.get("paths", {})

    metadata_csv = Path(args.metadata_csv or paths["metadata_csv"])
    images_dir = Path(args.images_dir or paths["images_dir"])
    tta_dir = Path(args.tta_dir or paths["tta_dir"])
    output_dir = Path(args.output_dir or paths["output_dir"])

    raw_dir = output_dir / "raw"
    tables_dir = output_dir / "tables"
    figs_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    metadata_df = pd.read_csv(metadata_csv)
    tta_preds_df = pd.read_csv(tta_dir / f"task{task}_tta_predictions.csv")

    if task == 1:
        case_attn_df = pd.read_csv(raw_dir / "task1_level_a_cross_attn.csv")
        win_npz = np.load(raw_dir / "task1_level_a_windows.npz")
        level_a = analyze_task1_level_a(
            case_attn_df=case_attn_df,
            full_win_t0_to_t1=win_npz["full_win_t0_to_t1"],
            full_win_t1_to_t0=win_npz["full_win_t1_to_t0"],
            full_win_cases=win_npz["full_win_cases"],
            metadata_df=metadata_df,
            tta_preds_df=tta_preds_df,
        )
        level_a["per_class_df"].to_csv(tables_dir / "level_a_cross_attn_per_class.csv", index=False)

        curated_df = pd.read_csv(raw_dir / "task1_level_b_curated.csv")
        lb_npz = np.load(raw_dir / "task1_level_b_rollout.npz")
        retina_df = _compute_task1_retina_table(
            curated_df=curated_df,
            maps_t0_pred=lb_npz["maps_t0_pred"],
            maps_t1_pred=lb_npz["maps_t1_pred"],
            maps_t0_true=lb_npz["maps_t0_true"],
            maps_t1_true=lb_npz["maps_t1_true"],
            images_dir=images_dir,
        )
        retina_df.to_csv(tables_dir / "level_b_retina_concentration.csv", index=False)
        curated_df.to_csv(tables_dir / "level_b_curated_cases.csv", index=False)

        figs = [
            plot_task1_level_a_overview(level_a, figs_dir).name,
            plot_task1_level_a_by_class(level_a, figs_dir).name,
            plot_task1_level_b_correct(
                curated_df, lb_npz["maps_t0_pred"], lb_npz["maps_t1_pred"],
                lb_npz["win_attn_t0_to_t1"], retina_df, images_dir, figs_dir,
            ).name,
            plot_task1_level_b_errors(
                curated_df, lb_npz["maps_t0_pred"], lb_npz["maps_t1_pred"],
                lb_npz["maps_t0_true"], lb_npz["maps_t1_true"],
                lb_npz["win_attn_t0_to_t1"], retina_df, images_dir, figs_dir,
            ).name,
            plot_retina_concentration(retina_df, task=1, out_dir=figs_dir, fig_name="05_level_b_retina_concentration.png").name,
        ]

        summary = {
            "task": 1,
            "level_a": {
                "n_cases_total": level_a["n_cases_total"],
                "n_full_5slice_windows": level_a["n_full_5slice_windows"],
                "overall_full_window": level_a["overall_full_window"],
                "window_size_effect": level_a["window_size_effect"],
                "correct_vs_error": level_a["correct_vs_error"],
                "per_class": level_a["per_class_df"].to_dict(orient="records"),
            },
            "level_b": {
                "n_curated_cases": int(len(curated_df)),
                "retina_concentration_summary": _summarize_retina_table(retina_df),
            },
            "figures_png": figs,
        }

    elif task == 2:
        mil_npz = np.load(raw_dir / "task2_level_a_mil.npz", allow_pickle=True)
        level_a = analyze_task2_level_a(
            vol_localizers=mil_npz["volume_localizers"],
            vol_att_clean=mil_npz["volume_attention_clean"],
            metadata_df=metadata_df,
            tta_preds_df=tta_preds_df,
        )
        level_a["per_class_df"].to_csv(tables_dir / "level_a_mil_per_class.csv", index=False)
        level_a["vol_df"].to_csv(tables_dir / "level_a_mil_per_volume.csv", index=False)

        curated_df = pd.read_csv(raw_dir / "task2_level_b_curated.csv")
        lb_npz = np.load(raw_dir / "task2_level_b_rollout.npz", allow_pickle=True)
        retina_df = _compute_task2_retina_table(
            curated_df=curated_df,
            maps_pred=lb_npz["maps_pred"],
            maps_true=lb_npz["maps_true"],
            mil_att=lb_npz["mil_attention"],
            metadata_df=metadata_df,
            images_dir=images_dir,
        )
        retina_df.to_csv(tables_dir / "level_b_retina_concentration.csv", index=False)
        curated_df.to_csv(tables_dir / "level_b_curated_volumes.csv", index=False)

        figs = [
            plot_task2_level_a_overview(level_a, figs_dir).name,
            plot_task2_level_b_correct(
                curated_df, lb_npz["maps_pred"], lb_npz["mil_attention"],
                retina_df, metadata_df, images_dir, figs_dir,
            ).name,
            plot_task2_level_b_errors(
                curated_df, lb_npz["maps_pred"], lb_npz["maps_true"], lb_npz["mil_attention"],
                retina_df, metadata_df, images_dir, figs_dir,
            ).name,
            plot_retina_concentration(retina_df, task=2, out_dir=figs_dir, fig_name="04_level_b_retina_concentration.png").name,
        ]

        summary = {
            "task": 2,
            "level_a": {
                "n_volumes": level_a["n_volumes"],
                "overall": level_a["overall"],
                "collapse_comparison": level_a["collapse_comparison"],
                "correct_vs_error": level_a["correct_vs_error"],
                "per_class": level_a["per_class_df"].to_dict(orient="records"),
            },
            "level_b": {
                "n_curated_volumes": int(len(curated_df)),
                "retina_concentration_summary": _summarize_retina_table(retina_df),
            },
            "figures_png": figs,
        }
    else:
        raise ValueError(f"Unsupported task '{task}'. Expected 1 or 2.")

    out_json = output_dir / f"task{task}_interpretability_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[INFO] Completed Task {task} interpretability analysis -> {out_json} ({len(figs)} PNG figures)")


if __name__ == "__main__":
    main()
