"""Level B interpretability: Gradient-weighted attention rollout over the deepest ViT blocks."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..data.transforms import build_oct_transforms
from ..engine.task1_runner import Task1Runner
from ..engine.task2_runner import Task2Runner


@dataclass
class RolloutConfig:
    """Configuration for gradient-weighted attention rollout on ViT-Large (24 blocks)."""

    start_block: int = 18  # Aggregate blocks [18..23] (last 6 of 24 blocks)
    end_block: int = 23    # Inclusive
    head_fusion: str = "mean"  # Mean over heads after ReLU(grad * attn)
    residual_alpha: float = 0.5  # Weight of identity residual vs attention per layer


@contextmanager
def _capture_vit_block_attentions(vit_net: torch.nn.Module, start_block: int, end_block: int):
    """Temporarily disable fused_attn on selected blocks and capture attention tensors + gradients."""
    records: dict[int, list[dict[str, torch.Tensor | None]]] = {
        idx: [] for idx in range(start_block, end_block + 1)
    }
    handles = []
    prev_fused: dict[int, bool] = {}

    for blk_idx in range(start_block, end_block + 1):
        blk = vit_net.blocks[blk_idx]
        prev_fused[blk_idx] = bool(getattr(blk.attn, "fused_attn", False))
        blk.attn.fused_attn = False

        def _make_hook(b_idx: int):
            def _fwd_hook(_module, _inputs, output: torch.Tensor):
                entry: dict[str, torch.Tensor | None] = {"attn": output.detach(), "grad": None}
                records[b_idx].append(entry)

                def _grad_hook(grad: torch.Tensor):
                    entry["grad"] = grad.detach()

                output.register_hook(_grad_hook)

            return _fwd_hook

        handles.append(blk.attn.attn_drop.register_forward_hook(_make_hook(blk_idx)))

    try:
        yield records
    finally:
        for h in handles:
            h.remove()
        for blk_idx, prev in prev_fused.items():
            vit_net.blocks[blk_idx].attn.fused_attn = prev


def _compute_grad_weighted_rollout(
    records: dict[int, list[dict[str, torch.Tensor | None]]],
    call_idx: int,
    cfg: RolloutConfig,
) -> np.ndarray:
    """Aggregate gradient-weighted attention across blocks [start_block..end_block] -> (S, 14, 14).

    Uses positive gradient-weighted attention per head (Chefer et al., CVPR 2021):
        A_bar^(l) = mean_h( max(0, grad^(l) * attn^(l)) )
    followed by residual-blended stochastic rollout across the deepest layers and extraction of
    the CLS-to-patch attention vector reshaped to (grid, grid).
    """
    block_indices = list(range(cfg.start_block, cfg.end_block + 1))
    first_attn = records[block_indices[0]][call_idx]["attn"]
    assert first_attn is not None
    n_slices, _, n_tokens, _ = first_attn.shape
    device = first_attn.device

    eye = torch.eye(n_tokens, device=device, dtype=torch.float32).unsqueeze(0).expand(n_slices, -1, -1)
    rollout = eye.clone()

    for blk_idx in block_indices:
        entry = records[blk_idx][call_idx]
        attn = entry["attn"]
        grad = entry["grad"]
        assert attn is not None and grad is not None, f"Missing attn/grad at block {blk_idx}, call {call_idx}"

        cam = (grad.float() * attn.float()).clamp(min=0.0)  # (S, H, T, T)
        if cfg.head_fusion == "max":
            cam = cam.max(dim=1).values
        else:
            cam = cam.mean(dim=1)  # (S, T, T)

        # Normalize per-row where positive gradient mass exists; zero-gradient rows pass through via residual I
        row_sums = cam.sum(dim=-1, keepdim=True)
        has_mass = row_sums > 1e-12
        cam_norm = torch.where(has_mass, cam / row_sums.clamp(min=1e-12), torch.zeros_like(cam))

        alpha = float(cfg.residual_alpha)
        layer_mat = torch.where(
            has_mass,
            alpha * eye + (1.0 - alpha) * cam_norm,
            eye,
        )
        rollout = torch.bmm(layer_mat, rollout)

    # Extract CLS token -> patch tokens (exclude CLS self-token index 0)
    cls_to_patches = rollout[:, 0, 1:]  # (S, N_patches)
    grid = int(round(cls_to_patches.shape[-1] ** 0.5))
    maps = cls_to_patches.reshape(n_slices, grid, grid).detach().cpu().numpy().astype(np.float32)

    # Normalize each non-zero slice map to [0, 1] for visualization (preserving zero maps if unattended)
    norm_maps = np.zeros_like(maps)
    for s in range(n_slices):
        m = maps[s]
        m_min, m_max = float(m.min()), float(m.max())
        if m_max - m_min > 1e-12:
            norm_maps[s] = (m - m_min) / (m_max - m_min)
        elif m_max > 0:
            norm_maps[s] = m / m_max
    return norm_maps


def extract_task1_level_b_rollout(
    runner: Task1Runner,
    curated_df: pd.DataFrame,
    volumes_csv: str,
    volumes_dir: str,
    data_cfg: dict[str, Any],
    rollout_cfg: RolloutConfig,
) -> dict[str, Any]:
    """Compute Level B spatial rollout maps + window cross-attention for curated Task 1 cases.

    For correct cases, computes rollout for the predicted (= true) class logit.
    For misclassified cases, computes dual rollouts: predicted class logit AND true class logit.
    """
    import ast
    from pathlib import Path

    runner.model.eval()
    vol_table = pd.read_csv(volumes_csv)
    vol_table["case_list"] = vol_table["case"].apply(lambda x: ast.literal_eval(str(x)))

    # Map case_id -> (vol_row_idx, slice_idx_in_volume)
    case_lookup: dict[int, tuple[int, int]] = {}
    for v_idx, c_list in enumerate(vol_table["case_list"]):
        for s_idx, c_id in enumerate(c_list):
            case_lookup[int(c_id)] = (v_idx, s_idx)

    tf = build_oct_transforms(
        keys=["oct_t0", "oct_t1"],
        image_size=data_cfg.get("image_size", 224),
        in_chans=data_cfg.get("in_chans", 3),
        normalize_data=data_cfg.get("normalize_data", True),
        is_train=False,
        include_label=False,
    )
    n_slices = int(data_cfg.get("n_slices", 5))
    vol_dir_path = Path(volumes_dir)

    results_meta: list[dict[str, Any]] = []
    maps_t0_pred: list[np.ndarray] = []
    maps_t1_pred: list[np.ndarray] = []
    maps_t0_true: list[np.ndarray] = []
    maps_t1_true: list[np.ndarray] = []
    win_attn_01_list: list[np.ndarray] = []
    win_attn_10_list: list[np.ndarray] = []

    bicross_mod = runner.model.cross_att.layers[0].cross_att

    for _, row in curated_df.iterrows():
        c_id = int(row["case"])
        true_cls = int(row["label"])
        v_idx, s_idx = case_lookup[c_id]
        v_row = vol_table.iloc[v_idx]
        c_list = v_row["case_list"]
        vol_len = len(c_list)

        # Determine the exact N=5 window (or trailing remainder window) matching _n_slice_forward
        n_full = vol_len // n_slices
        rem = vol_len % n_slices
        if rem > 0 and s_idx >= vol_len - rem:
            w_start, w_end = vol_len - rem, vol_len
        else:
            chunk_idx = s_idx // n_slices
            w_start, w_end = chunk_idx * n_slices, (chunk_idx + 1) * n_slices
        pos_in_win = s_idx - w_start

        sample = tf(
            {
                "oct_t0": str(vol_dir_path / str(v_row["volume_ti"])),
                "oct_t1": str(vol_dir_path / str(v_row["volume_ti+1"])),
            }
        )
        x_0 = sample["oct_t0"].as_tensor()[w_start:w_end].unsqueeze(0).to(runner.device)
        x_1 = sample["oct_t1"].as_tensor()[w_start:w_end].unsqueeze(0).to(runner.device)

        # Capture exact window cross-attention matrices
        win_a01_holder: list[np.ndarray] = []
        win_a10_holder: list[np.ndarray] = []

        def _ca_hook(module, inputs, _out):
            with torch.no_grad():
                u1, u2 = inputs[0], inputs[1]
                sc = module.d_out_kq ** 0.5
                a01 = torch.softmax(((u1 @ module.W_query_1) @ (u2 @ module.W_key_2).transpose(1, 2)) / sc, dim=-1)
                a10 = torch.softmax(((u2 @ module.W_query_2) @ (u1 @ module.W_key_1).transpose(1, 2)) / sc, dim=-1)
                win_a01_holder.append(a01[0].cpu().numpy().astype(np.float32))
                win_a10_holder.append(a10[0].cpu().numpy().astype(np.float32))

        def _run_target(target_cls: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            runner.model.zero_grad(set_to_none=True)
            with _capture_vit_block_attentions(runner.model.net, rollout_cfg.start_block, rollout_cfg.end_block) as recs:
                with torch.enable_grad():
                    in_0 = x_0.detach().clone().requires_grad_(True)
                    in_1 = x_1.detach().clone().requires_grad_(True)
                    logits = runner.model(in_0, in_1)  # (win_len, 4)
                    scalar = logits[pos_in_win, target_cls]
                    scalar.backward()
                m_t0 = _compute_grad_weighted_rollout(recs, call_idx=0, cfg=rollout_cfg)[pos_in_win]
                m_t1 = _compute_grad_weighted_rollout(recs, call_idx=1, cfg=rollout_cfg)[pos_in_win]
                probs_np = torch.softmax(logits[pos_in_win].detach().float(), dim=-1).cpu().numpy().astype(np.float32)
            return m_t0, m_t1, probs_np

        ca_h = bicross_mod.register_forward_hook(_ca_hook)
        try:
            # First run on predicted class (from clean forward)
            with torch.inference_mode():
                clean_logits = runner.model(x_0, x_1)
                pred_cls = int(clean_logits[pos_in_win].argmax().item())
        finally:
            ca_h.remove()

        m0_pred, m1_pred, probs_slice = _run_target(pred_cls)
        if pred_cls == true_cls:
            m0_true, m1_true = m0_pred.copy(), m1_pred.copy()
        else:
            m0_true, m1_true, _ = _run_target(true_cls)

        # Pad window attention to (5, 5) with NaN if trailing remainder window < 5
        pad_a01 = np.full((n_slices, n_slices), np.nan, dtype=np.float32)
        pad_a10 = np.full((n_slices, n_slices), np.nan, dtype=np.float32)
        wl = w_end - w_start
        pad_a01[:wl, :wl] = win_a01_holder[0]
        pad_a10[:wl, :wl] = win_a10_holder[0]

        maps_t0_pred.append(m0_pred)
        maps_t1_pred.append(m1_pred)
        maps_t0_true.append(m0_true)
        maps_t1_true.append(m1_true)
        win_attn_01_list.append(pad_a01)
        win_attn_10_list.append(pad_a10)

        rec = dict(row)
        rec["pred_rollout_check"] = pred_cls
        rec["window_len"] = int(wl)
        rec["pos_in_window"] = int(pos_in_win)
        for c in range(4):
            rec[f"prob_clean_check_c{c}"] = float(probs_slice[c])
        results_meta.append(rec)

    return {
        "curated_meta_df": pd.DataFrame(results_meta),
        "maps_t0_pred": np.stack(maps_t0_pred, axis=0),
        "maps_t1_pred": np.stack(maps_t1_pred, axis=0),
        "maps_t0_true": np.stack(maps_t0_true, axis=0),
        "maps_t1_true": np.stack(maps_t1_true, axis=0),
        "win_attn_t0_to_t1": np.stack(win_attn_01_list, axis=0),
        "win_attn_t1_to_t0": np.stack(win_attn_10_list, axis=0),
    }


def extract_task2_level_b_rollout(
    runner: Task2Runner,
    curated_vol_df: pd.DataFrame,
    volumes_dir: str,
    data_cfg: dict[str, Any],
    rollout_cfg: RolloutConfig,
) -> dict[str, Any]:
    """Compute Level B spatial rollout maps (25, 14, 14) + MIL attention weights for curated Task 2 volumes."""
    from pathlib import Path

    runner.model.eval()
    tf = build_oct_transforms(
        keys=["oct"],
        image_size=data_cfg.get("image_size", 224),
        in_chans=data_cfg.get("in_chans", 3),
        normalize_data=data_cfg.get("normalize_data", True),
        is_train=False,
        include_label=False,
    )
    vol_dir_path = Path(volumes_dir)

    results_meta: list[dict[str, Any]] = []
    maps_pred_list: list[np.ndarray] = []
    maps_true_list: list[np.ndarray] = []
    att_list: list[np.ndarray] = []

    for _, row in curated_vol_df.iterrows():
        loc = str(row["LOCALIZER"])
        vol_name = loc.replace(".png", ".nii.gz")
        true_cls = int(row["label"])

        sample = tf({"oct": str(vol_dir_path / vol_name)})
        x = sample["oct"].as_tensor().unsqueeze(0).to(runner.device)  # (1, 25, 3, 224, 224)

        with torch.inference_mode():
            clean_logits, clean_att = runner.model(x, return_att=True)
            pred_cls = int(clean_logits[0].argmax().item())
            att_np = clean_att[0, :, 0].detach().cpu().numpy().astype(np.float32)
            probs_np = torch.softmax(clean_logits[0].float(), dim=-1).detach().cpu().numpy().astype(np.float32)

        def _run_target(target_cls: int) -> np.ndarray:
            runner.model.zero_grad(set_to_none=True)
            with _capture_vit_block_attentions(runner.model.net, rollout_cfg.start_block, rollout_cfg.end_block) as recs:
                with torch.enable_grad():
                    in_x = x.detach().clone().requires_grad_(True)
                    logits = runner.model(in_x, return_att=False)
                    logits[0, target_cls].backward()
                return _compute_grad_weighted_rollout(recs, call_idx=0, cfg=rollout_cfg)  # (25, 14, 14)

        m_pred = _run_target(pred_cls)
        if pred_cls == true_cls:
            m_true = m_pred.copy()
        else:
            m_true = _run_target(true_cls)

        maps_pred_list.append(m_pred)
        maps_true_list.append(m_true)
        att_list.append(att_np)

        rec = dict(row)
        rec["pred_rollout_check"] = pred_cls
        rec["mil_w_max"] = float(att_np.max())
        rec["mil_top1_slice"] = int(np.argmax(att_np))
        for c in range(3):
            rec[f"prob_clean_check_c{c}"] = float(probs_np[c])
        results_meta.append(rec)

    return {
        "curated_meta_df": pd.DataFrame(results_meta),
        "maps_pred": np.stack(maps_pred_list, axis=0),  # (N_vol, 25, 14, 14)
        "maps_true": np.stack(maps_true_list, axis=0),  # (N_vol, 25, 14, 14)
        "mil_attention": np.stack(att_list, axis=0),    # (N_vol, 25)
    }
