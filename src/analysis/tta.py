"""GPU-resident stochastic Test-Time Augmentation (TTA) inference for Task 1 and Task 2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from monai.data import DataLoader
from tqdm import tqdm

from ..engine.task1_runner import Task1Runner
from ..engine.task2_runner import Task2Runner


@dataclass
class TTAConfig:
    """Configuration for training-matched stochastic Test-Time Augmentation."""

    n_passes: int = 16  # Pass 0 is clean deterministic; passes 1..n_passes-1 are stochastic TTA
    hflip_prob: float = 0.5
    intensity_scale_factor: float = 0.2
    gaussian_noise_prob: float = 0.5
    gaussian_noise_std: float = 0.1
    seed: int = 100


def _sample_tta_pair(
    x_0: torch.Tensor,
    x_1: torch.Tensor,
    cfg: TTAConfig,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply consistent training-matched OCT augmentations to a paired volume ``(x_0, x_1)``."""
    out_0 = x_0
    out_1 = x_1

    # Horizontal B-scan mirror flip (width axis = -1)
    if torch.rand((), generator=gen, device=x_0.device).item() < cfg.hflip_prob:
        out_0 = torch.flip(out_0, dims=[-1])
        out_1 = torch.flip(out_1, dims=[-1])

    # Shared multiplicative intensity scaling in [1 - f, 1 + f]
    if cfg.intensity_scale_factor > 0.0:
        delta = (2.0 * torch.rand((), generator=gen, device=x_0.device).item() - 1.0) * cfg.intensity_scale_factor
        scale = 1.0 + delta
        out_0 = out_0 * scale
        out_1 = out_1 * scale

    # Additive Gaussian noise (same coin flip for pair, independent per-visit sensor noise)
    if cfg.gaussian_noise_std > 0.0 and torch.rand((), generator=gen, device=x_0.device).item() < cfg.gaussian_noise_prob:
        noise_0 = torch.randn(out_0.shape, generator=gen, device=out_0.device, dtype=out_0.dtype) * cfg.gaussian_noise_std
        noise_1 = torch.randn(out_1.shape, generator=gen, device=out_1.device, dtype=out_1.dtype) * cfg.gaussian_noise_std
        out_0 = out_0 + noise_0
        out_1 = out_1 + noise_1

    return out_0, out_1


def _sample_tta_single(
    x: torch.Tensor,
    cfg: TTAConfig,
    gen: torch.Generator,
) -> torch.Tensor:
    """Apply training-matched OCT augmentations to a single volume tensor ``(B, D, C, H, W)``."""
    out = x
    if torch.rand((), generator=gen, device=x.device).item() < cfg.hflip_prob:
        out = torch.flip(out, dims=[-1])

    if cfg.intensity_scale_factor > 0.0:
        delta = (2.0 * torch.rand((), generator=gen, device=x.device).item() - 1.0) * cfg.intensity_scale_factor
        out = out * (1.0 + delta)

    if cfg.gaussian_noise_std > 0.0 and torch.rand((), generator=gen, device=x.device).item() < cfg.gaussian_noise_prob:
        noise = torch.randn(out.shape, generator=gen, device=out.device, dtype=out.dtype) * cfg.gaussian_noise_std
        out = out + noise

    return out


@torch.inference_mode()
def run_task1_tta_inference(
    runner: Task1Runner,
    inf_loader: DataLoader,
    tta_cfg: TTAConfig,
    n_slice_inference: bool = True,
    n_slices: int = 5,
    max_volumes: int | None = None,
) -> dict[str, Any]:
    """Run clean + stochastic TTA inference for Task 1, returning case-sorted logits and probabilities."""
    if tta_cfg.n_passes < 1:
        raise ValueError("tta_cfg.n_passes must be >= 1.")

    runner.model.eval()
    gen = torch.Generator(device=runner.device)
    gen.manual_seed(tta_cfg.seed)

    all_cases: list[int] = []
    all_logits: list[np.ndarray] = []  # each (V_slices, T, C)
    all_probs: list[np.ndarray] = []   # each (V_slices, T, C)

    total = min(len(inf_loader), max_volumes) if max_volumes is not None else len(inf_loader)
    for vol_idx, batch in enumerate(tqdm(inf_loader, total=total, desc="Task 1 TTA Inference", unit="vol")):
        if max_volumes is not None and vol_idx >= max_volumes:
            break

        x_0 = batch["oct_t0"].as_tensor().to(runner.device, non_blocking=True)
        x_1 = batch["oct_t1"].as_tensor().to(runner.device, non_blocking=True)
        batch_cases = [int(c.item()) if torch.is_tensor(c) else int(c) for c in batch["case"]]

        pass_logits: list[np.ndarray] = []
        pass_probs: list[np.ndarray] = []

        for pass_idx in range(tta_cfg.n_passes):
            if pass_idx == 0:
                in_0, in_1 = x_0, x_1
            else:
                in_0, in_1 = _sample_tta_pair(x_0, x_1, tta_cfg, gen)

            if n_slice_inference:
                logits = runner._n_slice_forward(in_0, in_1, n_slices=n_slices)
            else:
                logits = runner.model(in_0, in_1)

            if torch.isnan(logits).any():
                raise RuntimeError(f"NaN detected in Task 1 logits (vol={vol_idx}, pass={pass_idx}).")

            probs = torch.softmax(logits.float(), dim=1)
            pass_logits.append(logits.detach().cpu().numpy().astype(np.float32))
            pass_probs.append(probs.detach().cpu().numpy().astype(np.float32))

        # Stack along pass axis -> (V_slices, T, C)
        vol_logits = np.stack(pass_logits, axis=1)
        vol_probs = np.stack(pass_probs, axis=1)

        if vol_logits.shape[0] != len(batch_cases):
            raise RuntimeError(
                f"Case count ({len(batch_cases)}) != slice count ({vol_logits.shape[0]}) at vol={vol_idx}."
            )

        all_cases.extend(batch_cases)
        all_logits.append(vol_logits)
        all_probs.append(vol_probs)

    cases_arr = np.asarray(all_cases, dtype=np.int64)
    logits_tta = np.concatenate(all_logits, axis=0)  # (N_cases, T, C)
    probs_tta = np.concatenate(all_probs, axis=0)    # (N_cases, T, C)

    order = np.argsort(cases_arr)
    cases_arr = cases_arr[order]
    logits_tta = logits_tta[order]
    probs_tta = probs_tta[order]

    return {
        "cases": cases_arr,
        "logits_tta": logits_tta,
        "probs_tta": probs_tta,
        "logits_clean": logits_tta[:, 0, :],
        "probs_clean": probs_tta[:, 0, :],
        "probs_tta_mean": probs_tta.mean(axis=1),
    }


@torch.inference_mode()
def run_task2_tta_inference(
    runner: Task2Runner,
    inf_loader: DataLoader,
    metadata_2d_df: pd.DataFrame,
    tta_cfg: TTAConfig,
    max_volumes: int | None = None,
) -> dict[str, Any]:
    """Run clean + stochastic TTA inference for Task 2, capturing MIL slice attention weights.

    Returns both volume-level arrays (keyed by ``LOCALIZER``) and case-level arrays broadcast to
    every row of ``metadata_2d_df`` (when ``max_volumes is None``; for smoke tests, broadcasts only
    to matching localizers).
    """
    if tta_cfg.n_passes < 1:
        raise ValueError("tta_cfg.n_passes must be >= 1.")

    runner.model.eval()
    gen = torch.Generator(device=runner.device)
    gen.manual_seed(tta_cfg.seed)

    localizers: list[str] = []
    all_logits: list[np.ndarray] = []     # each (B, T, C)
    all_probs: list[np.ndarray] = []      # each (B, T, C)
    all_att_clean: list[np.ndarray] = []  # each (B, D)

    total = min(len(inf_loader), max_volumes) if max_volumes is not None else len(inf_loader)
    for vol_idx, batch in enumerate(tqdm(inf_loader, total=total, desc="Task 2 TTA Inference", unit="vol")):
        if max_volumes is not None and vol_idx >= max_volumes:
            break

        volumes = batch["oct"].as_tensor().to(runner.device, non_blocking=True)
        batch_localizers = [str(v).replace(".nii.gz", ".png") for v in batch["volume_name"]]

        pass_logits: list[np.ndarray] = []
        pass_probs: list[np.ndarray] = []

        for pass_idx in range(tta_cfg.n_passes):
            if pass_idx == 0:
                logits, att = runner.model(volumes, return_att=True)
                # att shape: (B, D, 1) -> (B, D)
                all_att_clean.append(att.squeeze(-1).detach().cpu().numpy().astype(np.float32))
            else:
                aug_vol = _sample_tta_single(volumes, tta_cfg, gen)
                logits = runner.model(aug_vol, return_att=False)

            if torch.isnan(logits).any():
                raise RuntimeError(f"NaN detected in Task 2 logits (vol={vol_idx}, pass={pass_idx}).")

            probs = torch.softmax(logits.float(), dim=1)
            pass_logits.append(logits.detach().cpu().numpy().astype(np.float32))
            pass_probs.append(probs.detach().cpu().numpy().astype(np.float32))

        vol_logits = np.stack(pass_logits, axis=1)  # (B, T, C)
        vol_probs = np.stack(pass_probs, axis=1)    # (B, T, C)

        localizers.extend(batch_localizers)
        all_logits.append(vol_logits)
        all_probs.append(vol_probs)

    vol_localizers = np.asarray(localizers)
    vol_logits_tta = np.concatenate(all_logits, axis=0)   # (N_vol, T, C)
    vol_probs_tta = np.concatenate(all_probs, axis=0)     # (N_vol, T, C)
    vol_att_clean = np.concatenate(all_att_clean, axis=0) # (N_vol, D)

    # Map volume predictions onto 2D case rows
    loc_to_idx = {loc: idx for idx, loc in enumerate(localizers)}
    if max_volumes is None:
        missing = set(metadata_2d_df["LOCALIZER"].unique()) - set(loc_to_idx.keys())
        if missing:
            raise KeyError(f"Missing Task 2 predictions for {len(missing)} localizers.")
        subset_df = metadata_2d_df
    else:
        subset_df = metadata_2d_df[metadata_2d_df["LOCALIZER"].isin(loc_to_idx)].copy()

    row_vol_indices = np.asarray([loc_to_idx[loc] for loc in subset_df["LOCALIZER"].values], dtype=np.int64)
    cases_arr = subset_df["case"].astype(np.int64).values
    case_logits_tta = vol_logits_tta[row_vol_indices]
    case_probs_tta = vol_probs_tta[row_vol_indices]

    order = np.argsort(cases_arr)
    cases_arr = cases_arr[order]
    case_logits_tta = case_logits_tta[order]
    case_probs_tta = case_probs_tta[order]

    return {
        "cases": cases_arr,
        "logits_tta": case_logits_tta,
        "probs_tta": case_probs_tta,
        "logits_clean": case_logits_tta[:, 0, :],
        "probs_clean": case_probs_tta[:, 0, :],
        "probs_tta_mean": case_probs_tta.mean(axis=1),
        "volume_localizers": vol_localizers,
        "volume_logits_tta": vol_logits_tta,
        "volume_probs_tta": vol_probs_tta,
        "volume_probs_clean": vol_probs_tta[:, 0, :],
        "volume_probs_tta_mean": vol_probs_tta.mean(axis=1),
        "volume_attention_clean": vol_att_clean,
    }
