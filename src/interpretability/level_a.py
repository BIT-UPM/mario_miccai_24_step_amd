"""Level A interpretability: Dataset-wide slice & cross-visit attention extraction and analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from monai.data import DataLoader
from scipy.stats import kruskal, mannwhitneyu, spearmanr
from tqdm import tqdm

from ..common.metrics import TASK1_CLASS_NAMES, TASK2_CLASS_NAMES
from ..engine.task1_runner import Task1Runner


def _row_metrics(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute diagonal weight, ±1 neighbor weight, >=2 context weight, mean offset, and norm entropy."""
    n = mat.shape[0]
    idx = np.arange(n)
    dist = np.abs(idx[:, None] - idx[None, :])
    diag_w = np.diag(mat)
    adj1_w = (mat * (dist == 1)).sum(axis=1)
    far_w = (mat * (dist >= 2)).sum(axis=1)
    mean_offset = (mat * dist).sum(axis=1)

    eps = 1e-12
    ent = -np.sum(np.clip(mat, eps, 1.0) * np.log(np.clip(mat, eps, 1.0)), axis=1)
    norm_ent = ent / np.log(float(n)) if n > 1 else np.zeros(n, dtype=np.float64)
    return diag_w, adj1_w, far_w, mean_offset, norm_ent


@torch.inference_mode()
def extract_task1_cross_attention(
    runner: Task1Runner,
    inf_loader: DataLoader,
    n_slices: int = 5,
    max_volumes: int | None = None,
) -> dict[str, Any]:
    """Extract bidirectional cross-attention matrices (t_i -> t_{i+1} and t_{i+1} -> t_i) for Task 1.

    Uses a read-only forward hook on ``model.cross_att.layers[0].cross_att`` without mutating model
    weights or forward outputs.
    """
    runner.model.eval()
    bicross_mod = runner.model.cross_att.layers[0].cross_att

    captured_t0_to_t1: list[np.ndarray] = []
    captured_t1_to_t0: list[np.ndarray] = []

    def _hook(module, inputs, _output):
        x_1, x_2 = inputs[0], inputs[1]
        scale = module.d_out_kq ** 0.5
        # forward_ca(x_1, x_2, W_query_1, W_key_2, W_value_2): t_i queries attend to t_{i+1} keys
        q1 = x_1 @ module.W_query_1
        k2 = x_2 @ module.W_key_2
        a_01 = torch.softmax((q1 @ k2.transpose(1, 2)) / scale, dim=-1)

        # forward_ca(x_2, x_1, W_query_2, W_key_1, W_value_1): t_{i+1} queries attend to t_i keys
        q2 = x_2 @ module.W_query_2
        k1 = x_1 @ module.W_key_1
        a_10 = torch.softmax((q2 @ k1.transpose(1, 2)) / scale, dim=-1)

        captured_t0_to_t1.append(a_01.detach().cpu().numpy().astype(np.float32))
        captured_t1_to_t0.append(a_10.detach().cpu().numpy().astype(np.float32))

    handle = bicross_mod.register_forward_hook(_hook)

    per_case_records: list[dict[str, Any]] = []
    full_win_t0_to_t1: list[np.ndarray] = []
    full_win_t1_to_t0: list[np.ndarray] = []
    full_win_cases: list[np.ndarray] = []

    try:
        total = min(len(inf_loader), max_volumes) if max_volumes is not None else len(inf_loader)
        for vol_idx, batch in enumerate(tqdm(inf_loader, total=total, desc="Task 1 Level A Cross-Attn", unit="vol")):
            if max_volumes is not None and vol_idx >= max_volumes:
                break

            captured_t0_to_t1.clear()
            captured_t1_to_t0.clear()

            x_0 = batch["oct_t0"].as_tensor().to(runner.device, non_blocking=True)
            x_1 = batch["oct_t1"].as_tensor().to(runner.device, non_blocking=True)
            batch_cases = [int(c.item()) if torch.is_tensor(c) else int(c) for c in batch["case"]]

            logits = runner._n_slice_forward(x_0, x_1, n_slices=n_slices)
            preds = logits.argmax(dim=1).detach().cpu().numpy()

            # Reassemble per-window attention matrices in exact slice order
            slice_cursor = 0
            for call_idx in range(len(captured_t0_to_t1)):
                a01_batch = captured_t0_to_t1[call_idx]  # (n_chunks, L, L)
                a10_batch = captured_t1_to_t0[call_idx]  # (n_chunks, L, L)
                n_chunks, win_len, _ = a01_batch.shape

                for ch in range(n_chunks):
                    m01 = a01_batch[ch].astype(np.float64)
                    m10 = a10_batch[ch].astype(np.float64)
                    win_case_ids = batch_cases[slice_cursor : slice_cursor + win_len]

                    if win_len == n_slices:
                        full_win_t0_to_t1.append(m01.astype(np.float32))
                        full_win_t1_to_t0.append(m10.astype(np.float32))
                        full_win_cases.append(np.asarray(win_case_ids, dtype=np.int64))

                    d01, a1_01, f01, off01, h01 = _row_metrics(m01)
                    d10, a1_10, f10, off10, h10 = _row_metrics(m10)
                    sym_l1 = np.abs(m01 - m10).sum(axis=1) * 0.5  # Total variation distance in [0, 1]

                    for pos in range(win_len):
                        per_case_records.append(
                            {
                                "case": win_case_ids[pos],
                                "pred_level_a": int(preds[slice_cursor + pos]),
                                "window_len": int(win_len),
                                "pos_in_window": int(pos),
                                "is_remainder_window": bool(win_len < n_slices),
                                "diag_t0_to_t1": float(d01[pos]),
                                "adj1_t0_to_t1": float(a1_01[pos]),
                                "far_t0_to_t1": float(f01[pos]),
                                "offset_t0_to_t1": float(off01[pos]),
                                "norm_ent_t0_to_t1": float(h01[pos]),
                                "diag_t1_to_t0": float(d10[pos]),
                                "adj1_t1_to_t0": float(a1_10[pos]),
                                "far_t1_to_t0": float(f10[pos]),
                                "offset_t1_to_t0": float(off10[pos]),
                                "norm_ent_t1_to_t0": float(h10[pos]),
                                "diag_mean": float(0.5 * (d01[pos] + d10[pos])),
                                "context_neighbor_share": float(1.0 - 0.5 * (d01[pos] + d10[pos])),
                                "offset_mean": float(0.5 * (off01[pos] + off10[pos])),
                                "norm_ent_mean": float(0.5 * (h01[pos] + h10[pos])),
                                "direction_tv_distance": float(sym_l1[pos]),
                            }
                        )
                    slice_cursor += win_len

            if slice_cursor != len(batch_cases):
                raise RuntimeError(
                    f"Slice cursor mismatch ({slice_cursor} != {len(batch_cases)}) at volume {vol_idx}."
                )
    finally:
        handle.remove()

    case_metrics_df = pd.DataFrame(per_case_records).sort_values(by="case").reset_index(drop=True)
    return {
        "case_metrics_df": case_metrics_df,
        "full_win_t0_to_t1": np.stack(full_win_t0_to_t1, axis=0) if full_win_t0_to_t1 else np.zeros((0, n_slices, n_slices), dtype=np.float32),
        "full_win_t1_to_t0": np.stack(full_win_t1_to_t0, axis=0) if full_win_t1_to_t0 else np.zeros((0, n_slices, n_slices), dtype=np.float32),
        "full_win_cases": np.stack(full_win_cases, axis=0) if full_win_cases else np.zeros((0, n_slices), dtype=np.int64),
    }


def analyze_task1_level_a(
    case_attn_df: pd.DataFrame,
    full_win_t0_to_t1: np.ndarray,
    full_win_t1_to_t0: np.ndarray,
    full_win_cases: np.ndarray,
    metadata_df: pd.DataFrame,
    tta_preds_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute quantitative dataset-wide Level A cross-attention summaries for Task 1."""
    df = pd.merge(case_attn_df, metadata_df[["case", "label", "BScan", "delta_t"]], on="case", how="inner", validate="one_to_one")
    df = pd.merge(df, tta_preds_df[["case", "pred_clean", "pred_tta", "conf_clean", "predictive_entropy"]], on="case", how="inner", validate="one_to_one")
    df["label"] = df["label"].astype(int)
    df["is_error"] = df["label"] != df["pred_clean"]

    # Restrict window-level diagnostics to standard N=5 windows for clean averaging (and report remainder count)
    df_full = df[~df["is_remainder_window"]].copy()

    per_class_rows = []
    for c, cname in TASK1_CLASS_NAMES.items():
        sub = df_full[df_full["label"] == c]
        per_class_rows.append(
            {
                "class_id": c,
                "class_name": cname,
                "n_full_window_cases": int(len(sub)),
                "mean_diag_t0_to_t1": float(sub["diag_t0_to_t1"].mean()),
                "mean_diag_t1_to_t0": float(sub["diag_t1_to_t0"].mean()),
                "mean_diag": float(sub["diag_mean"].mean()),
                "mean_neighbor_share": float(sub["context_neighbor_share"].mean()),
                "mean_adj1_share": float(0.5 * (sub["adj1_t0_to_t1"].mean() + sub["adj1_t1_to_t0"].mean())),
                "mean_far_share": float(0.5 * (sub["far_t0_to_t1"].mean() + sub["far_t1_to_t0"].mean())),
                "mean_slice_offset": float(sub["offset_mean"].mean()),
                "mean_norm_entropy": float(sub["norm_ent_mean"].mean()),
                "mean_direction_tv": float(sub["direction_tv_distance"].mean()),
            }
        )
    per_class_df = pd.DataFrame(per_class_rows)

    # Correct vs Error stats on full 5-slice windows
    corr = df_full[~df_full["is_error"]]
    err = df_full[df_full["is_error"]]
    corr_vs_err: dict[str, Any] = {}
    for col in ("diag_mean", "context_neighbor_share", "offset_mean", "norm_ent_mean", "direction_tv_distance"):
        stat = mannwhitneyu(err[col], corr[col], alternative="two-sided")
        r_eff = float((2.0 * stat.statistic) / (len(err) * len(corr)) - 1.0)
        corr_vs_err[col] = {
            "correct_mean": float(corr[col].mean()),
            "error_mean": float(err[col].mean()),
            "mann_whitney_p": float(stat.pvalue),
            "rank_biserial_r": r_eff,
        }

    # Kruskal-Wallis across 4 classes
    _, kw_diag_p = kruskal(*[df_full[df_full["label"] == c]["diag_mean"].values for c in range(4)])
    _, kw_ent_p = kruskal(*[df_full[df_full["label"] == c]["norm_ent_mean"].values for c in range(4)])

    # Remainder window (<5 slices) vs full 5-slice window accuracy comparison
    rem_df = df[df["is_remainder_window"]]
    window_effect = {
        "full_5slice_n": int(len(df_full)),
        "full_5slice_error_rate": float(df_full["is_error"].mean()),
        "remainder_lt5_n": int(len(rem_df)),
        "remainder_lt5_error_rate": float(rem_df["is_error"].mean()) if len(rem_df) else float("nan"),
    }

    # Mean 5x5 matrices overall and per dominant window class
    mean_mat_01 = full_win_t0_to_t1.mean(axis=0).tolist()
    mean_mat_10 = full_win_t1_to_t0.mean(axis=0).tolist()

    # Window-level class breakdown (using majority/center slice true label in each 5-slice window)
    case_to_label = df.set_index("case")["label"].to_dict()
    case_to_err = df.set_index("case")["is_error"].to_dict()
    center_labels = np.array([case_to_label[int(row[2])] for row in full_win_cases])
    center_errs = np.array([case_to_err[int(row[2])] for row in full_win_cases])

    per_class_mats: dict[str, dict[str, Any]] = {}
    for c, cname in TASK1_CLASS_NAMES.items():
        m = center_labels == c
        if m.any():
            per_class_mats[cname] = {
                "n_windows": int(m.sum()),
                "t0_to_t1": full_win_t0_to_t1[m].mean(axis=0).tolist(),
                "t1_to_t0": full_win_t1_to_t0[m].mean(axis=0).tolist(),
            }

    return {
        "n_cases_total": int(len(df)),
        "n_full_5slice_windows": int(len(full_win_cases)),
        "overall_full_window": {
            "mean_diag_t0_to_t1": float(df_full["diag_t0_to_t1"].mean()),
            "mean_diag_t1_to_t0": float(df_full["diag_t1_to_t0"].mean()),
            "mean_diag": float(df_full["diag_mean"].mean()),
            "mean_neighbor_share": float(df_full["context_neighbor_share"].mean()),
            "mean_slice_offset": float(df_full["offset_mean"].mean()),
            "mean_norm_entropy": float(df_full["norm_ent_mean"].mean()),
            "mean_direction_tv": float(df_full["direction_tv_distance"].mean()),
            "kruskal_diag_across_classes_p": float(kw_diag_p),
            "kruskal_ent_across_classes_p": float(kw_ent_p),
        },
        "window_size_effect": window_effect,
        "correct_vs_error": corr_vs_err,
        "per_class_df": per_class_df,
        "per_case_df": df,
        "mean_matrix_t0_to_t1": mean_mat_01,
        "mean_matrix_t1_to_t0": mean_mat_10,
        "per_class_matrices": per_class_mats,
        "correct_window_t0_to_t1": full_win_t0_to_t1[~center_errs].mean(axis=0).tolist(),
        "error_window_t0_to_t1": full_win_t0_to_t1[center_errs].mean(axis=0).tolist(),
    }


def analyze_task2_level_a(
    vol_localizers: np.ndarray,
    vol_att_clean: np.ndarray,
    metadata_df: pd.DataFrame,
    tta_preds_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute dataset-wide Level A MIL attention statistics across all 189 Task 2 test volumes."""
    merged = pd.merge(metadata_df, tta_preds_df, on="case", how="inner", validate="one_to_one")
    merged["label"] = merged["label"].astype(int)
    merged["pred_clean"] = merged["pred_clean"].astype(int)
    merged["pred_tta"] = merged["pred_tta"].astype(int)

    vol_meta = (
        merged.groupby("LOCALIZER", as_index=False)
        .agg(
            n_orig_slices=("case", "count"),
            side_eye=("side_eye", "first"),
            sex=("sex", "first"),
            age=("age", "first"),
            num_current_visit=("num_current_visit", "first"),
            label=("label", "first"),
            pred_clean=("pred_clean", "first"),
            pred_tta=("pred_tta", "first"),
            conf_clean=("conf_clean", "first"),
            conf_tta=("conf_tta", "first"),
            predictive_entropy=("predictive_entropy", "first"),
            epistemic_mi=("epistemic_mi", "first"),
        )
    )

    eps = 1e-12
    n_slices = vol_att_clean.shape[1]
    max_ent = np.log(float(n_slices))
    slice_positions = np.arange(n_slices, dtype=np.float64)

    att_records = []
    for idx, loc in enumerate(vol_localizers):
        w = np.asarray(vol_att_clean[idx], dtype=np.float64)
        w = w / max(eps, w.sum())
        w_sorted = np.sort(w)[::-1]
        ent = float(-np.sum(np.clip(w, eps, 1.0) * np.log(np.clip(w, eps, 1.0))))
        eff_slices = float(np.exp(ent))
        peak_idx = int(np.argmax(w))
        center_mass = float(w[8:17].sum())  # Central 9 of 25 slices (indices 8..16, center=12)
        weighted_pos = float(np.sum(w * slice_positions))

        att_records.append(
            {
                "LOCALIZER": str(loc),
                "mil_w_max": float(w_sorted[0]),
                "mil_top3_mass": float(w_sorted[:3].sum()),
                "mil_top5_mass": float(w_sorted[:5].sum()),
                "mil_entropy": ent,
                "mil_norm_entropy": float(ent / max_ent),
                "mil_effective_slices": eff_slices,
                "mil_peak_slice_idx": peak_idx,
                "mil_dist_from_center": abs(peak_idx - 12),
                "mil_central_mass": center_mass,
                "mil_weighted_slice_pos": weighted_pos,
                "is_collapsed_wmax_gt_08": bool(w_sorted[0] > 0.8),
                "is_collapsed_wmax_gt_05": bool(w_sorted[0] > 0.5),
            }
        )

    att_df = pd.DataFrame(att_records)
    vol_df = pd.merge(vol_meta, att_df, on="LOCALIZER", how="inner", validate="one_to_one")
    vol_df["is_error"] = vol_df["label"] != vol_df["pred_clean"]

    # Per-class MIL attention summary
    per_class_rows = []
    for c, cname in TASK2_CLASS_NAMES.items():
        sub = vol_df[vol_df["label"] == c]
        per_class_rows.append(
            {
                "class_id": c,
                "class_name": cname,
                "n_volumes": int(len(sub)),
                "error_rate": float(sub["is_error"].mean()),
                "mean_w_max": float(sub["mil_w_max"].mean()),
                "median_w_max": float(sub["mil_w_max"].median()),
                "pct_collapsed_gt08": float(sub["is_collapsed_wmax_gt_08"].mean()),
                "pct_collapsed_gt05": float(sub["is_collapsed_wmax_gt_05"].mean()),
                "mean_top3_mass": float(sub["mil_top3_mass"].mean()),
                "mean_effective_slices": float(sub["mil_effective_slices"].mean()),
                "mean_mil_norm_entropy": float(sub["mil_norm_entropy"].mean()),
                "mean_central_mass": float(sub["mil_central_mass"].mean()),
                "mean_dist_from_center": float(sub["mil_dist_from_center"].mean()),
            }
        )
    per_class_df = pd.DataFrame(per_class_rows)

    # Correct vs Error MIL attention stats
    corr = vol_df[~vol_df["is_error"]]
    err = vol_df[vol_df["is_error"]]
    corr_vs_err: dict[str, Any] = {}
    for col in ("mil_w_max", "mil_effective_slices", "mil_norm_entropy", "mil_central_mass", "mil_dist_from_center"):
        stat = mannwhitneyu(err[col], corr[col], alternative="two-sided")
        r_eff = float((2.0 * stat.statistic) / (len(err) * len(corr)) - 1.0)
        corr_vs_err[col] = {
            "correct_mean": float(corr[col].mean()),
            "error_mean": float(err[col].mean()),
            "mann_whitney_p": float(stat.pvalue),
            "rank_biserial_r": r_eff,
        }

    # Spearman correlations: MIL concentration vs confidence & predictive entropy
    rho_conf, p_conf = spearmanr(vol_df["mil_w_max"], vol_df["conf_clean"])
    rho_ent, p_ent = spearmanr(vol_df["mil_w_max"], vol_df["predictive_entropy"])

    # Collapse rate comparison (w_max > 0.8 vs <= 0.8)
    col_hi = vol_df[vol_df["is_collapsed_wmax_gt_08"]]
    col_lo = vol_df[~vol_df["is_collapsed_wmax_gt_08"]]

    # Mean attention profile per class & overall
    loc_to_idx = {str(l): i for i, l in enumerate(vol_localizers)}
    per_class_profiles = {}
    for c, cname in TASK2_CLASS_NAMES.items():
        idxs = [loc_to_idx[l] for l in vol_df[vol_df["label"] == c]["LOCALIZER"]]
        per_class_profiles[cname] = vol_att_clean[idxs].mean(axis=0).tolist()

    return {
        "n_volumes": int(len(vol_df)),
        "overall": {
            "mean_w_max": float(vol_df["mil_w_max"].mean()),
            "median_w_max": float(vol_df["mil_w_max"].median()),
            "pct_collapsed_gt08": float(vol_df["is_collapsed_wmax_gt_08"].mean()),
            "pct_collapsed_gt05": float(vol_df["is_collapsed_wmax_gt_05"].mean()),
            "mean_top3_mass": float(vol_df["mil_top3_mass"].mean()),
            "mean_effective_slices": float(vol_df["mil_effective_slices"].mean()),
            "median_effective_slices": float(vol_df["mil_effective_slices"].median()),
            "mean_central_mass": float(vol_df["mil_central_mass"].mean()),
            "spearman_wmax_vs_conf": {"rho": float(rho_conf), "p": float(p_conf)},
            "spearman_wmax_vs_pred_entropy": {"rho": float(rho_ent), "p": float(p_ent)},
        },
        "collapse_comparison": {
            "wmax_gt_08_n": int(len(col_hi)),
            "wmax_gt_08_error_rate": float(col_hi["is_error"].mean()) if len(col_hi) else float("nan"),
            "wmax_gt_08_mean_conf": float(col_hi["conf_clean"].mean()) if len(col_hi) else float("nan"),
            "wmax_le_08_n": int(len(col_lo)),
            "wmax_le_08_error_rate": float(col_lo["is_error"].mean()) if len(col_lo) else float("nan"),
            "wmax_le_08_mean_conf": float(col_lo["conf_clean"].mean()) if len(col_lo) else float("nan"),
        },
        "correct_vs_error": corr_vs_err,
        "per_class_df": per_class_df,
        "vol_df": vol_df,
        "mean_profile_all": vol_att_clean.mean(axis=0).tolist(),
        "per_class_profiles": per_class_profiles,
    }
