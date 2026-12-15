#!/usr/bin/env python3
"""GPU extraction CLI for two-level interpretability (Level A cross-attn/MIL + Level B rollout)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.config import load_yaml_config, resolve_device, seed_everything
from src.data import create_task1_inference_loader
from src.engine import Task1Runner, Task2Runner
from src.interpretability.case_selection import (
    select_task1_curated_cases,
    select_task2_curated_volumes,
)
from src.interpretability.level_a import extract_task1_cross_attention
from src.interpretability.rollout import (
    RolloutConfig,
    extract_task1_level_b_rollout,
    extract_task2_level_b_rollout,
)
from src.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract Level A (slice/cross-visit) and Level B (spatial rollout) interpretability artifacts."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to interpretability YAML config.")
    parser.add_argument("--metadata-csv", type=Path, default=None, help="2D case-level metadata CSV.")
    parser.add_argument("--volumes-csv", type=Path, default=None, help="3D volume metadata CSV.")
    parser.add_argument("--volumes-dir", type=Path, default=None, help="Directory with 3D NIfTI volumes.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Trained model checkpoint (.pt).")
    parser.add_argument("--tta-dir", type=Path, default=None, help="Directory with saved TTA inference outputs.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to save raw interpretability outputs.")
    parser.add_argument("--max-volumes", type=int, default=None, help="Optional volume cap for Level A smoke test.")
    parser.add_argument("--max-curated", type=int, default=None, help="Optional cap on curated Level B cases (smoke test).")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader workers.")
    parser.add_argument("--device", type=str, default=None, help="Device override (auto, cuda, cpu).")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    return parser.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    cfg = load_yaml_config(args.config)
    task = int(cfg["task"])

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 100))
    seed_everything(seed)

    paths = cfg.get("paths", {})
    data_cfg = dict(cfg.get("data", {}))
    model_cfg = dict(cfg.get("model", {}))
    r_cfg_raw = dict(cfg.get("rollout", {}))
    if args.num_workers is not None:
        data_cfg["num_workers"] = args.num_workers

    rollout_cfg = RolloutConfig(
        start_block=int(r_cfg_raw.get("start_block", 18)),
        end_block=int(r_cfg_raw.get("end_block", 23)),
        head_fusion=str(r_cfg_raw.get("head_fusion", "mean")),
        residual_alpha=float(r_cfg_raw.get("residual_alpha", 0.5)),
    )

    metadata_csv = Path(args.metadata_csv or paths["metadata_csv"])
    volumes_csv = Path(args.volumes_csv or paths["volumes_csv"])
    volumes_dir = Path(args.volumes_dir or paths["volumes_dir"])
    checkpoint = Path(args.checkpoint or paths["checkpoint"])
    tta_dir = Path(args.tta_dir or paths["tta_dir"])
    output_dir = Path(args.output_dir or paths["output_dir"])
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device or cfg.get("device", "auto"))
    print(f"[INFO] Task {task} interpretability extraction on device={device} (blocks {rollout_cfg.start_block}..{rollout_cfg.end_block})")

    metadata_df = pd.read_csv(metadata_csv)
    tta_preds_df = pd.read_csv(tta_dir / f"task{task}_tta_predictions.csv")
    model = build_model(task, model_cfg)

    if task == 1:
        runner = Task1Runner(model=model, cfg=cfg, device=device, output_dir=output_dir)
        runner.load_checkpoint(checkpoint, strict=True)

        # Level A: full test set bidirectional cross-attention
        inf_loader = create_task1_inference_loader(volumes_csv, volumes_dir, data_cfg)
        level_a = extract_task1_cross_attention(
            runner=runner,
            inf_loader=inf_loader,
            n_slices=int(data_cfg.get("n_slices", 5)),
            max_volumes=args.max_volumes,
        )
        level_a["case_metrics_df"].to_csv(raw_dir / "task1_level_a_cross_attn.csv", index=False)
        np.savez_compressed(
            raw_dir / "task1_level_a_windows.npz",
            full_win_t0_to_t1=level_a["full_win_t0_to_t1"],
            full_win_t1_to_t0=level_a["full_win_t1_to_t0"],
            full_win_cases=level_a["full_win_cases"],
        )

        # Level B: curated cases spatial gradient-weighted attention rollout
        curated_df = select_task1_curated_cases(metadata_df, tta_preds_df)
        if args.max_curated is not None:
            curated_df = curated_df.head(args.max_curated).copy()
        print(f"[INFO] Running Task 1 Level B rollout on {len(curated_df)} curated cases...")
        level_b = extract_task1_level_b_rollout(
            runner=runner,
            curated_df=curated_df,
            volumes_csv=str(volumes_csv),
            volumes_dir=str(volumes_dir),
            data_cfg=data_cfg,
            rollout_cfg=rollout_cfg,
        )
        level_b["curated_meta_df"].to_csv(raw_dir / "task1_level_b_curated.csv", index=False)
        np.savez_compressed(
            raw_dir / "task1_level_b_rollout.npz",
            cases=level_b["curated_meta_df"]["case"].astype(np.int64).values,
            maps_t0_pred=level_b["maps_t0_pred"],
            maps_t1_pred=level_b["maps_t1_pred"],
            maps_t0_true=level_b["maps_t0_true"],
            maps_t1_true=level_b["maps_t1_true"],
            win_attn_t0_to_t1=level_b["win_attn_t0_to_t1"],
            win_attn_t1_to_t0=level_b["win_attn_t1_to_t0"],
        )
        n_curated = len(curated_df)

    elif task == 2:
        runner = Task2Runner(model=model, cfg=cfg, device=device, output_dir=output_dir)
        runner.load_checkpoint(checkpoint, strict=True)

        # Level A MIL attention weights already saved in task2_tta_raw.npz; copy/export cleanly into raw_dir
        tta_raw = np.load(tta_dir / "task2_tta_raw.npz", allow_pickle=True)
        np.savez_compressed(
            raw_dir / "task2_level_a_mil.npz",
            volume_localizers=tta_raw["volume_localizers"],
            volume_attention_clean=tta_raw["volume_attention_clean"],
        )

        # Level B: curated volumes spatial gradient-weighted attention rollout
        curated_df = select_task2_curated_volumes(metadata_df, tta_preds_df)
        if args.max_curated is not None:
            curated_df = curated_df.head(args.max_curated).copy()
        print(f"[INFO] Running Task 2 Level B rollout on {len(curated_df)} curated volumes...")
        level_b = extract_task2_level_b_rollout(
            runner=runner,
            curated_vol_df=curated_df,
            volumes_dir=str(volumes_dir),
            data_cfg=data_cfg,
            rollout_cfg=rollout_cfg,
        )
        level_b["curated_meta_df"].to_csv(raw_dir / "task2_level_b_curated.csv", index=False)
        np.savez_compressed(
            raw_dir / "task2_level_b_rollout.npz",
            localizers=level_b["curated_meta_df"]["LOCALIZER"].astype(str).values,
            maps_pred=level_b["maps_pred"],
            maps_true=level_b["maps_true"],
            mil_attention=level_b["mil_attention"],
        )
        n_curated = len(curated_df)
    else:
        raise ValueError(f"Unsupported task '{task}'. Expected 1 or 2.")

    meta = {
        "task": task,
        "checkpoint": checkpoint.name,
        "seed": seed,
        "rollout_config": {
            "start_block": rollout_cfg.start_block,
            "end_block": rollout_cfg.end_block,
            "head_fusion": rollout_cfg.head_fusion,
            "residual_alpha": rollout_cfg.residual_alpha,
        },
        "n_curated_level_b": n_curated,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (raw_dir / f"task{task}_interpretability_run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[INFO] Completed Task {task} interpretability extraction in {meta['elapsed_seconds']}s -> {raw_dir}")


if __name__ == "__main__":
    main()
