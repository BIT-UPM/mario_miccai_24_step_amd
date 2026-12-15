"""Publication-ready PNG visualizations (300 DPI) for Level A and Level B interpretability."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from ..common.metrics import TASK1_CLASS_NAMES, TASK2_CLASS_NAMES
from .anatomical import segment_oct_retina_band, upsample_heatmap

PALETTE = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "figure.titlesize": 12.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "savefig.dpi": 300,
        }
    )


def _save_png(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _overlay_rollout(ax: plt.Axes, img_gray: np.ndarray, heatmap_14x14: np.ndarray, title: str, title_color: str = "black") -> None:
    up = upsample_heatmap(heatmap_14x14, img_gray.shape)
    vmax = max(1e-6, float(up.max()))
    ax.imshow(img_gray, cmap="gray")
    ax.imshow(up / vmax, cmap="inferno", alpha=0.48, vmin=0.0, vmax=1.0)
    ax.axis("off")
    ax.set_title(title, fontsize=8.0, color=title_color)


def _plot_5x5_matrix(ax: plt.Axes, mat: np.ndarray, title: str, highlight_row: int | None = None) -> None:
    valid = ~np.isnan(mat)
    n = int(valid[:, 0].sum()) if valid.any() else mat.shape[0]
    sub = mat[:n, :n]
    im = ax.imshow(sub, cmap="viridis", vmin=0.0, vmax=max(0.45, float(np.nanmax(sub))))
    for i in range(n):
        for j in range(n):
            v = sub[i, j]
            col = "black" if v > 0.55 * max(0.45, float(np.nanmax(sub))) else "white"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=col, fontsize=7.5)
    if highlight_row is not None and 0 <= highlight_row < n:
        rect = plt.Rectangle((-0.5, highlight_row - 0.5), n, 1.0, fill=False, edgecolor="#ff3333", linewidth=2.2)
        ax.add_patch(rect)
    ax.grid(False)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"s{j+1}" for j in range(n)], fontsize=7.5)
    ax.set_yticklabels([f"s{i+1}" for i in range(n)], fontsize=7.5)
    ax.set_title(title, fontsize=8.0)


# ---------------------------------------------------------------------------
# Task 1 Plots
# ---------------------------------------------------------------------------
def plot_task1_level_a_overview(level_a: dict[str, Any], out_dir: Path) -> Path:
    """Dataset-wide Task 1 Level A cross-attention summary figure."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))

    # (A) Mean 5x5 t_i -> t_{i+1}
    mat01 = np.asarray(level_a["mean_matrix_t0_to_t1"], dtype=np.float64)
    im0 = axes[0, 0].imshow(mat01, cmap="Blues", vmin=0.0, vmax=max(0.5, mat01.max()))
    for i in range(5):
        for j in range(5):
            axes[0, 0].text(j, i, f"{mat01[i, j]:.3f}", ha="center", va="center",
                            color="white" if mat01[i, j] > 0.35 else "black", fontsize=9)
    axes[0, 0].grid(False)
    axes[0, 0].set_xticks(range(5))
    axes[0, 0].set_yticks(range(5))
    axes[0, 0].set_xticklabels([f"t_{{i+1}} s{j+1}" for j in range(5)])
    axes[0, 0].set_yticklabels([f"t_i s{i+1}" for i in range(5)])
    axes[0, 0].set_title(f"Mean Cross-Attention t_i → t_{{i+1}} (N={level_a['n_full_5slice_windows']} windows)")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    # (B) Mean 5x5 t_{i+1} -> t_i
    mat10 = np.asarray(level_a["mean_matrix_t1_to_t0"], dtype=np.float64)
    im1 = axes[0, 1].imshow(mat10, cmap="Blues", vmin=0.0, vmax=max(0.5, mat10.max()))
    for i in range(5):
        for j in range(5):
            axes[0, 1].text(j, i, f"{mat10[i, j]:.3f}", ha="center", va="center",
                            color="white" if mat10[i, j] > 0.35 else "black", fontsize=9)
    axes[0, 1].grid(False)
    axes[0, 1].set_xticks(range(5))
    axes[0, 1].set_yticks(range(5))
    axes[0, 1].set_xticklabels([f"t_i s{j+1}" for j in range(5)])
    axes[0, 1].set_yticklabels([f"t_{{i+1}} s{i+1}" for i in range(5)])
    axes[0, 1].set_title("Mean Cross-Attention t_{i+1} → t_i")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # (C) Per-class stacked attention decomposition (Self/Diag vs ±1 Neighbor vs >=2 Distant)
    ax = axes[1, 0]
    pc = level_a["per_class_df"]
    x = np.arange(len(pc))
    d_vals = pc["mean_diag"].values
    a1_vals = pc["mean_adj1_share"].values
    far_vals = pc["mean_far_share"].values
    ax.bar(x, d_vals, width=0.55, color="#1f77b4", label="Same Slice (Diagonal k→k)")
    ax.bar(x, a1_vals, width=0.55, bottom=d_vals, color="#6baed6", label="Adjacent Neighbors (k±1)")
    ax.bar(x, far_vals, width=0.55, bottom=d_vals + a1_vals, color="#bdd7e7", label="Distant Context (|Δk|≥2)")
    for i, dv in enumerate(d_vals):
        ax.text(i, dv / 2.0, f"{dv*100:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(r['class_id'])}: {r['class_name']}\n(n={int(r['n_full_window_cases'])})" for _, r in pc.iterrows()])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Mean Attention Weight Share")
    ax.set_title(f"Cross-Visit Context Allocation by True Class (Kruskal p={level_a['overall_full_window']['kruskal_diag_across_classes_p']:.1e})")
    ax.legend(loc="upper right", fontsize=7.8)

    # (D) Correct vs Error: Diagonal dominance & Normalized Entropy
    ax = axes[1, 1]
    df_full = level_a["per_case_df"]
    df_full = df_full[~df_full["is_remainder_window"]]
    corr = df_full[~df_full["is_error"]]
    err = df_full[df_full["is_error"]]
    metrics = ["diag_mean", "context_neighbor_share", "norm_ent_mean", "direction_tv_distance"]
    labels = ["Diagonal\nWeight", "Neighbor\nShare", "Norm.\nEntropy", "Direction\nTV Dist."]
    pos_c = np.arange(len(metrics)) * 2.4
    pos_e = pos_c + 0.85
    bp1 = ax.boxplot([corr[m].values for m in metrics], positions=pos_c, widths=0.65, patch_artist=True, showfliers=False, medianprops={"color": "black", "lw": 1.4})
    bp2 = ax.boxplot([err[m].values for m in metrics], positions=pos_e, widths=0.65, patch_artist=True, showfliers=False, medianprops={"color": "black", "lw": 1.4})
    for b in bp1["boxes"]:
        b.set_facecolor("#2ca02c")
        b.set_alpha(0.75)
    for b in bp2["boxes"]:
        b.set_facecolor("#d62728")
        b.set_alpha(0.75)
    xlabels = [f"{lbl}\n(r={level_a['correct_vs_error'][m]['rank_biserial_r']:+.2f})" for m, lbl in zip(metrics, labels)]
    ax.set_xticks(pos_c + 0.425)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Value")
    ax.set_title("Cross-Attention Metrics: Correct vs. Misclassified")
    ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["Correct", "Error"], loc="upper right")

    fig.suptitle("MARIO Task 1 — Level A: Dataset-Wide Bidirectional Cross-Attention Analysis", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_png(fig, out_dir / "01_level_a_cross_attention_overview.png")


def plot_task1_level_a_by_class(level_a: dict[str, Any], out_dir: Path) -> Path:
    """Plot 5x5 mean cross-attention matrices (t_i -> t_{i+1}) stratified by center-slice class."""
    _configure_style()
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.1))
    mats = level_a["per_class_matrices"]
    for idx, (c, cname) in enumerate(TASK1_CLASS_NAMES.items()):
        ax = axes[idx]
        info = mats[cname]
        mat = np.asarray(info["t0_to_t1"], dtype=np.float64)
        im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=max(0.5, mat.max()))
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                        color="white" if mat[i, j] > 0.35 else "black", fontsize=8.5)
        ax.grid(False)
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels([f"s{j+1}" for j in range(5)])
        ax.set_yticklabels([f"s{i+1}" for i in range(5)])
        ax.set_xlabel("Visit t_{i+1} Slice")
        if idx == 0:
            ax.set_ylabel("Visit t_i Slice")
        ax.set_title(f"{c}: {cname} (n={info['n_windows']} wins)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("MARIO Task 1 — Level A: Mean Cross-Attention (t_i → t_{i+1}) Stratified by Class", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return _save_png(fig, out_dir / "02_level_a_cross_attention_by_class.png")


def plot_task1_level_b_correct(
    curated_meta_df: pd.DataFrame,
    maps_t0_pred: np.ndarray,
    maps_t1_pred: np.ndarray,
    win_attn_01: np.ndarray,
    retina_df: pd.DataFrame,
    images_dir: Path,
    out_dir: Path,
) -> Path:
    """Plot spatial gradient-weighted rollout + 5x5 cross-attention for 6 High-Confidence Correct Task 1 cases."""
    _configure_style()
    mask = curated_meta_df["archetype"] == "high_conf_correct"
    indices = np.where(mask.values)[0]
    n_rows = len(indices)

    fig, axes = plt.subplots(n_rows, 4, figsize=(15.5, 2.85 * n_rows), gridspec_kw={"width_ratios": [1.15, 1.15, 0.78, 0.82]})
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    ret_lookup = retina_df.set_index(["case", "target_type", "visit"]).to_dict("index")

    for r, idx in enumerate(indices):
        row = curated_meta_df.iloc[idx]
        c_id = int(row["case"])
        lbl = int(row["label"])
        pos = int(row["pos_in_window"])
        img0 = np.array(Image.open(images_dir / str(row["image_at_ti"])).convert("L"))
        img1 = np.array(Image.open(images_dir / str(row["image_at_ti+1"])).convert("L"))

        r0 = ret_lookup[(c_id, "pred", "t0")]
        r1 = ret_lookup[(c_id, "pred", "t1")]

        _overlay_rollout(
            axes[r, 0], img0, maps_t0_pred[idx],
            f"Case {c_id} | t_i (Pat {int(row['id_patient'])}, {row['side_eye']}, BScan {int(row['BScan'])})\nRetina={r0['retina_attention_share']*100:.0f}% (Enr={r0['retina_enrichment_ratio']:.2f}x)",
        )
        _overlay_rollout(
            axes[r, 1], img1, maps_t1_pred[idx],
            f"t_{{i+1}} (Δt={int(row['delta_t'])}d) | True=Pred: {TASK1_CLASS_NAMES[lbl]}\nRetina={r1['retina_attention_share']*100:.0f}% (Enr={r1['retina_enrichment_ratio']:.2f}x)",
            title_color="#15803d",
        )
        _plot_5x5_matrix(axes[r, 2], win_attn_01[idx], f"Cross-Attn t_i→t_{{i+1}}\n(Row s{pos+1})", highlight_row=pos)

        ax_b = axes[r, 3]
        probs = [float(row[f"prob_clean_check_c{c}"]) for c in range(4)]
        y_pos = np.arange(4)
        bars = ax_b.barh(y_pos, probs, color=[PALETTE[c] for c in range(4)], alpha=0.85)
        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels([TASK1_CLASS_NAMES[c] for c in range(4)], fontsize=8)
        ax_b.set_xlim(0, 1.08)
        for b, pv in zip(bars, probs):
            ax_b.text(pv + 0.02, b.get_y() + b.get_height() / 2, f"{pv:.2f}", va="center", fontsize=7.5)
        ax_b.set_title(f"H={row['predictive_entropy']:.2f}, MI={row['epistemic_mi']:.3f}", fontsize=8.0)

    fig.suptitle("MARIO Task 1 — Level B: Spatial Rollout (Blocks 18–23) on High-Confidence Correct Cases", fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    return _save_png(fig, out_dir / "03_level_b_correct_rollout.png")


def plot_task1_level_b_errors(
    curated_meta_df: pd.DataFrame,
    maps_t0_pred: np.ndarray,
    maps_t1_pred: np.ndarray,
    maps_t0_true: np.ndarray,
    maps_t1_true: np.ndarray,
    win_attn_01: np.ndarray,
    retina_df: pd.DataFrame,
    images_dir: Path,
    out_dir: Path,
) -> Path:
    """Plot dual Pred-class vs True-class spatial rollout + 5x5 cross-attention for 6 High-Confidence Task 1 errors."""
    _configure_style()
    mask = curated_meta_df["archetype"] == "high_conf_error"
    indices = np.where(mask.values)[0]
    n_rows = len(indices)

    fig, axes = plt.subplots(n_rows, 5, figsize=(18.5, 2.9 * n_rows), gridspec_kw={"width_ratios": [1.05, 1.05, 1.05, 1.05, 0.8]})
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    ret_lookup = retina_df.set_index(["case", "target_type", "visit"]).to_dict("index")

    for r, idx in enumerate(indices):
        row = curated_meta_df.iloc[idx]
        c_id = int(row["case"])
        t_cls = int(row["label"])
        p_cls = int(row["pred_rollout_check"])
        pos = int(row["pos_in_window"])
        img0 = np.array(Image.open(images_dir / str(row["image_at_ti"])).convert("L"))
        img1 = np.array(Image.open(images_dir / str(row["image_at_ti+1"])).convert("L"))

        rp0 = ret_lookup[(c_id, "pred", "t0")]
        rp1 = ret_lookup[(c_id, "pred", "t1")]
        rt0 = ret_lookup[(c_id, "true", "t0")]
        rt1 = ret_lookup[(c_id, "true", "t1")]

        _overlay_rollout(
            axes[r, 0], img0, maps_t0_pred[idx],
            f"Case {c_id} | Pred({TASK1_CLASS_NAMES[p_cls]}) on t_i\nP={row[f'prob_clean_check_c{p_cls}']:.2f}, Ret={rp0['retina_attention_share']*100:.0f}% (Enr={rp0['retina_enrichment_ratio']:.2f}x)",
            title_color="#b91c1c",
        )
        _overlay_rollout(
            axes[r, 1], img1, maps_t1_pred[idx],
            f"Pred({TASK1_CLASS_NAMES[p_cls]}) on t_{{i+1}} (Δt={int(row['delta_t'])}d)\nRet={rp1['retina_attention_share']*100:.0f}% (Enr={rp1['retina_enrichment_ratio']:.2f}x)",
            title_color="#b91c1c",
        )
        _overlay_rollout(
            axes[r, 2], img0, maps_t0_true[idx],
            f"True({TASK1_CLASS_NAMES[t_cls]}) on t_i\nP={row[f'prob_clean_check_c{t_cls}']:.2f}, Ret={rt0['retina_attention_share']*100:.0f}% (Enr={rt0['retina_enrichment_ratio']:.2f}x)",
            title_color="#1d4ed8",
        )
        _overlay_rollout(
            axes[r, 3], img1, maps_t1_true[idx],
            f"True({TASK1_CLASS_NAMES[t_cls]}) on t_{{i+1}}\nRet={rt1['retina_attention_share']*100:.0f}% (Enr={rt1['retina_enrichment_ratio']:.2f}x)",
            title_color="#1d4ed8",
        )
        _plot_5x5_matrix(
            axes[r, 4], win_attn_01[idx],
            f"Cross-Attn t_i→t_{{i+1}}\n(Row s{pos+1}, H={row['predictive_entropy']:.2f})",
            highlight_row=pos,
        )

    fig.suptitle(
        "MARIO Task 1 — Level B: Dual Spatial Rollout on High-Confidence Misclassifications (Red: Predicted Logit | Blue: True Logit)",
        fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    return _save_png(fig, out_dir / "04_level_b_error_dual_rollout.png")


# ---------------------------------------------------------------------------
# Task 2 Plots
# ---------------------------------------------------------------------------
def plot_task2_level_a_overview(level_a: dict[str, Any], out_dir: Path) -> Path:
    """Dataset-wide Task 2 Level A MIL slice attention analysis across all 189 volumes."""
    _configure_style()
    vol_df = level_a["vol_df"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    # (A) Mean 25-slice MIL attention profile by True Class
    ax = axes[0, 0]
    xs = np.arange(1, 26)
    for c, cname in TASK2_CLASS_NAMES.items():
        prof = level_a["per_class_profiles"][cname]
        n_v = int((vol_df["label"] == c).sum())
        ax.plot(xs, prof, lw=2.0, marker="o", ms=3.5, color=PALETTE[c], label=f"{c}: {cname} (n={n_v})")
    ax.axvspan(9, 17, color="#94a3b8", alpha=0.15, label="Central 9 slices")
    ax.set_xlabel("Standardized 25-Slice Index")
    ax.set_ylabel("Mean MIL Attention Weight")
    ax.set_title("Mean MIL Slice Attention Profile by True Class")
    ax.legend(loc="upper right")

    # (B) Peak weight w_max & Effective slices by Correct vs Error
    ax = axes[0, 1]
    corr = vol_df[~vol_df["is_error"]]
    err = vol_df[vol_df["is_error"]]
    bins = np.linspace(0, 1, 21)
    ax.hist(corr["mil_w_max"], bins=bins, density=True, alpha=0.55, color="#2ca02c", label=f"Correct (n={len(corr)}, med={corr['mil_w_max'].median():.2f})")
    ax.hist(err["mil_w_max"], bins=bins, density=True, alpha=0.55, color="#d62728", label=f"Error (n={len(err)}, med={err['mil_w_max'].median():.2f})")
    ax.axvline(0.8, color="black", ls="--", lw=1.2, label="Collapse threshold (0.8)")
    ax.set_xlabel("Max Single-Slice MIL Attention Weight ($w_{\\max}$)")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of Single-Slice MIL Concentration ($w_{\\max}$)")
    ax.legend(loc="upper left")

    # (C) Scatter: w_max vs Clean Confidence (colored by True Class, X marker for Error)
    ax = axes[1, 0]
    for c, cname in TASK2_CLASS_NAMES.items():
        sub_c = vol_df[(vol_df["label"] == c) & (~vol_df["is_error"])]
        sub_e = vol_df[(vol_df["label"] == c) & (vol_df["is_error"])]
        if len(sub_c):
            ax.scatter(sub_c["mil_w_max"], sub_c["conf_clean"], color=PALETTE[c], s=26, alpha=0.65, marker="o", label=f"{cname} (Correct)")
        if len(sub_e):
            ax.scatter(sub_e["mil_w_max"], sub_e["conf_clean"], color=PALETTE[c], s=42, alpha=0.9, marker="x", linewidths=1.8, label=f"{cname} (Error)")
    rho = level_a["overall"]["spearman_wmax_vs_conf"]["rho"]
    pval = level_a["overall"]["spearman_wmax_vs_conf"]["p"]
    ax.set_xlabel("Max Single-Slice MIL Weight ($w_{\\max}$)")
    ax.set_ylabel("Model Confidence (Clean Pass)")
    ax.set_title(f"MIL Attention Concentration vs. Confidence (Spearman ρ={rho:+.2f}, p={pval:.1e})")
    ax.legend(loc="lower right", fontsize=7.5, ncol=2)

    # (D) Per-class Effective Slices & Collapse Rate (>0.8)
    ax = axes[1, 1]
    pc = level_a["per_class_df"]
    x = np.arange(len(pc))
    bars = ax.bar(x, pc["pct_collapsed_gt08"] * 100, width=0.5, color="#e6550d", alpha=0.85)
    for b, eff in zip(bars, pc["mean_effective_slices"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                f"{b.get_height():.1f}%\n(eff={eff:.1f} sl)", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(r['class_id'])}: {r['class_name']}\n(n={int(r['n_volumes'])})" for _, r in pc.iterrows()])
    ax.set_ylim(0, 108)
    ax.set_ylabel("% Volumes with Single-Slice Collapse ($w_{\\max} > 0.8$)")
    ax.set_title("Per-Class MIL Attention Collapse & Effective Slice Count")

    fig.suptitle("MARIO Task 2 — Level A: Dataset-Wide MIL Slice Attention Analysis (N=189 Volumes)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_png(fig, out_dir / "01_level_a_mil_attention_overview.png")


def _reconstruct_task2_25_slices(metadata_2d_df: pd.DataFrame, loc: str) -> tuple[list[str], list[int]]:
    sub = metadata_2d_df[metadata_2d_df["LOCALIZER"] == loc].sort_values(by="BScan")
    fns = sub["image"].tolist()
    bscans = sub["BScan"].tolist()
    n = len(fns)
    if n < 25:
        add = 25 - n
        s = add // 2
        e = add - s
        return [fns[0]] * s + fns + [fns[-1]] * e, [bscans[0]] * s + bscans + [bscans[-1]] * e
    if n > 25:
        rem = n - 25
        s = rem // 2
        e = rem - s
        return (fns[s:-e] if e > 0 else fns[s:]), (bscans[s:-e] if e > 0 else bscans[s:])
    return fns, bscans


def plot_task2_level_b_correct(
    curated_meta_df: pd.DataFrame,
    maps_pred: np.ndarray,
    mil_att: np.ndarray,
    retina_df: pd.DataFrame,
    metadata_2d_df: pd.DataFrame,
    images_dir: Path,
    out_dir: Path,
) -> Path:
    """Plot MIL attention curve + top-3 attended slice spatial rollouts for 4 Correct Task 2 volumes."""
    _configure_style()
    indices = np.where((curated_meta_df["archetype"] == "high_conf_correct").values)[0]
    n_rows = len(indices)

    fig, axes = plt.subplots(n_rows, 4, figsize=(16.5, 2.95 * n_rows), gridspec_kw={"width_ratios": [1.05, 1.05, 1.05, 1.0]})
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    ret_lookup = retina_df.set_index(["LOCALIZER", "target_type", "slice_rank"]).to_dict("index")

    for r, idx in enumerate(indices):
        row = curated_meta_df.iloc[idx]
        loc = str(row["LOCALIZER"])
        lbl = int(row["label"])
        att = mil_att[idx]
        fns_25, bs_25 = _reconstruct_task2_25_slices(metadata_2d_df, loc)
        top3 = np.argsort(att)[::-1][:3]

        for k, s_idx in enumerate(top3):
            img = np.array(Image.open(images_dir / fns_25[s_idx]).convert("L"))
            rk = ret_lookup[(loc, "pred", k + 1)]
            ret_txt = "0-grad" if np.isnan(rk["retina_attention_share"]) else f"Ret={rk['retina_attention_share']*100:.0f}% (Enr={rk['retina_enrichment_ratio']:.2f}x)"
            _overlay_rollout(
                axes[r, k], img, maps_pred[idx, s_idx],
                f"Top-{k+1} (s={s_idx+1}/25, BScan={bs_25[s_idx]}, w={att[s_idx]:.2f})\n{ret_txt}",
                title_color="#15803d" if k == 0 else "black",
            )

        ax_c = axes[r, 3]
        ax_c.plot(np.arange(1, 26), att, color="#1f77b4", lw=1.6, marker="o", ms=3)
        ax_c.scatter(top3 + 1, att[top3], color="#d62728", s=28, zorder=5)
        ax_c.set_xlabel("25-Slice Index", fontsize=8)
        ax_c.set_ylabel("MIL Weight", fontsize=8)
        ax_c.set_title(
            f"{loc.replace('.png', '')} (orig={int(row['n_orig_slices'])}sl)\nTrue=Pred: {TASK2_CLASS_NAMES[lbl]} (P={row[f'prob_clean_check_c{lbl}']:.2f}, H={row['predictive_entropy']:.2f})",
            fontsize=8.0, color="#15803d", fontweight="bold",
        )

    fig.suptitle("MARIO Task 2 — Level B: Spatial Rollout (Blocks 18–23) on High-Confidence Correct Volumes", fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return _save_png(fig, out_dir / "02_level_b_correct_rollout.png")


def plot_task2_level_b_errors(
    curated_meta_df: pd.DataFrame,
    maps_pred: np.ndarray,
    maps_true: np.ndarray,
    mil_att: np.ndarray,
    retina_df: pd.DataFrame,
    metadata_2d_df: pd.DataFrame,
    images_dir: Path,
    out_dir: Path,
) -> Path:
    """Plot dual Pred-class vs True-class spatial rollout on Top-2 MIL-attended slices + attention curve for 6 Task 2 errors."""
    _configure_style()
    indices = np.where((curated_meta_df["archetype"] == "high_conf_error").values)[0]
    n_rows = len(indices)

    fig, axes = plt.subplots(n_rows, 5, figsize=(19.0, 2.95 * n_rows), gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0, 0.95]})
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    ret_lookup = retina_df.set_index(["LOCALIZER", "target_type", "slice_rank"]).to_dict("index")

    for r, idx in enumerate(indices):
        row = curated_meta_df.iloc[idx]
        loc = str(row["LOCALIZER"])
        t_cls = int(row["label"])
        p_cls = int(row["pred_rollout_check"])
        att = mil_att[idx]
        fns_25, bs_25 = _reconstruct_task2_25_slices(metadata_2d_df, loc)
        top2 = np.argsort(att)[::-1][:2]

        for k, s_idx in enumerate(top2):
            img = np.array(Image.open(images_dir / fns_25[s_idx]).convert("L"))
            rp = ret_lookup[(loc, "pred", k + 1)]
            rt = ret_lookup[(loc, "true", k + 1)]
            p_txt = "0-grad" if np.isnan(rp["retina_attention_share"]) else f"Ret={rp['retina_attention_share']*100:.0f}% (Enr={rp['retina_enrichment_ratio']:.2f}x)"
            t_txt = "0-grad" if np.isnan(rt["retina_attention_share"]) else f"Ret={rt['retina_attention_share']*100:.0f}% (Enr={rt['retina_enrichment_ratio']:.2f}x)"

            _overlay_rollout(
                axes[r, k], img, maps_pred[idx, s_idx],
                f"Pred({TASK2_CLASS_NAMES[p_cls]}) Top-{k+1} (s={s_idx+1}, w={att[s_idx]:.2f})\n{p_txt}",
                title_color="#b91c1c",
            )
            _overlay_rollout(
                axes[r, k + 2], img, maps_true[idx, s_idx],
                f"True({TASK2_CLASS_NAMES[t_cls]}) Top-{k+1} (s={s_idx+1}, BScan={bs_25[s_idx]})\n{t_txt}",
                title_color="#1d4ed8",
            )

        ax_c = axes[r, 4]
        ax_c.plot(np.arange(1, 26), att, color="#1f77b4", lw=1.6, marker="o", ms=3)
        ax_c.scatter(top2 + 1, att[top2], color="#d62728", s=28, zorder=5)
        ax_c.set_xlabel("25-Slice Index", fontsize=8)
        ax_c.set_ylabel("MIL Weight", fontsize=8)
        ax_c.set_title(
            f"{loc.replace('.png', '')} (orig={int(row['n_orig_slices'])}sl)\nTrue:{TASK2_CLASS_NAMES[t_cls]}→Pred:{TASK2_CLASS_NAMES[p_cls]} (P={row[f'prob_clean_check_c{p_cls}']:.2f}, H={row['predictive_entropy']:.2f})",
            fontsize=7.8, color="#b91c1c", fontweight="bold",
        )

    fig.suptitle(
        "MARIO Task 2 — Level B: Dual Spatial Rollout on Prominent Volume Errors (Red: Predicted Logit | Blue: True Logit)",
        fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    return _save_png(fig, out_dir / "03_level_b_error_dual_rollout.png")


# ---------------------------------------------------------------------------
# Shared Anatomical Concentration Plot (Level B)
# ---------------------------------------------------------------------------
def plot_retina_concentration(retina_df: pd.DataFrame, task: int, out_dir: Path, fig_name: str) -> Path:
    """Plot Retina-vs-Background attention share, Enrichment Ratio, and Border-Artifact share."""
    _configure_style()
    valid = retina_df.dropna(subset=["retina_attention_share"]).copy()
    valid["group"] = valid["archetype"].map({"high_conf_correct": "Correct", "high_conf_error": "Error"}) + "\n(" + valid["target_type"] + " logit)"

    groups = [g for g in ["Correct\n(pred logit)", "Error\n(pred logit)", "Error\n(true logit)"] if g in valid["group"].unique()]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    # (1) Retina attention share
    ax = axes[0]
    data1 = [valid[valid["group"] == g]["retina_attention_share"].values * 100 for g in groups]
    bp = ax.boxplot(data1, patch_artist=True, labels=groups, medianprops={"color": "black", "lw": 1.5})
    colors = ["#2ca02c", "#d62728", "#1f77b4"]
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    mean_area = valid["retina_area_fraction"].mean() * 100
    ax.axhline(mean_area, color="black", ls="--", lw=1.2, label=f"Mean Retina Area ({mean_area:.1f}%)")
    ax.set_ylabel("Attention Mass on Retinal Tissue (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Retina Tissue Attention Share")
    ax.legend(loc="lower right", fontsize=8)

    # (2) Retina Enrichment Ratio (>1 = focused on retina above uniform chance)
    ax = axes[1]
    data2 = [valid[valid["group"] == g]["retina_enrichment_ratio"].values for g in groups]
    bp2 = ax.boxplot(data2, patch_artist=True, labels=groups, medianprops={"color": "black", "lw": 1.5})
    for patch, col in zip(bp2["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.axhline(1.0, color="black", ls="--", lw=1.2, label="Uniform Chance (1.0x)")
    ax.set_ylabel("Retina Enrichment Ratio (Share / Area)")
    ax.set_title("Anatomical Enrichment Ratio (>1 = Retina-Focused)")
    ax.legend(loc="lower right", fontsize=8)

    # (3) Black-border artifact attention share
    ax = axes[2]
    data3 = [valid[valid["group"] == g]["border_artifact_share"].values * 100 for g in groups]
    bp3 = ax.boxplot(data3, patch_artist=True, labels=groups, medianprops={"color": "black", "lw": 1.5})
    for patch, col in zip(bp3["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.set_ylabel("Attention Mass on Black Borders (%)")
    ax.set_title("Black-Border / Padding Shortcut Check")

    fig.suptitle(f"MARIO Task {task} — Level B: Retina-vs-Background Spatial Concentration (Curated Cases)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_png(fig, out_dir / fig_name)
