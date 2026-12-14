#!/usr/bin/env python3
"""Unified training CLI for MARIO MICCAI 2024 Task 1 and Task 2 models."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.distributed import destroy_process_group, init_process_group

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mario_amd.common.config import load_yaml_config, resolve_device, seed_everything
from mario_amd.data import create_task1_dataloaders, create_task2_dataloaders
from mario_amd.engine import Task1Runner, Task2Runner
from mario_amd.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MARIO Task 1 or Task 2 model.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML training configuration.")
    parser.add_argument("--train-csv", type=Path, default=None, help="Override training 3D CSV path.")
    parser.add_argument("--train-volumes-dir", type=Path, default=None, help="Override training NIfTI directory.")
    parser.add_argument("--val-csv", type=Path, default=None, help="Override validation 3D CSV path.")
    parser.add_argument("--val-volumes-dir", type=Path, default=None, help="Override validation NIfTI directory.")
    parser.add_argument("--pretrained-backbone", type=Path, default=None, help="Override RETFound backbone weights.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override experiment output directory.")
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g., auto, cuda, cpu).")
    parser.add_argument("--epochs", type=int, default=None, help="Override total training epochs.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on steps/epoch (for smoke tests).")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training batch size.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--ddp", action="store_true", help="Enable DistributedDataParallel (use with torchrun).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    task = int(cfg["task"])

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 100))
    seed_everything(seed)

    paths = cfg.setdefault("paths", {})
    data_cfg = cfg.setdefault("data", {})
    model_cfg = cfg.setdefault("model", {})
    train_cfg = cfg.setdefault("training", {})

    if args.train_csv is not None:
        paths["train_csv"] = str(args.train_csv)
    if args.train_volumes_dir is not None:
        paths["train_volumes_dir"] = str(args.train_volumes_dir)
    if args.val_csv is not None:
        paths["val_csv"] = str(args.val_csv)
    if args.val_volumes_dir is not None:
        paths["val_volumes_dir"] = str(args.val_volumes_dir)
    if args.pretrained_backbone is not None:
        model_cfg["pretrained_backbone"] = str(args.pretrained_backbone)
    if args.output_dir is not None:
        paths["output_dir"] = str(args.output_dir)
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.max_steps is not None:
        train_cfg["max_steps"] = args.max_steps
    if args.batch_size is not None:
        data_cfg["batch_size"] = args.batch_size

    local_rank = 0
    if args.ddp:
        init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)

    try:
        device = resolve_device(args.device or cfg.get("device", "auto"))
        if task == 1:
            train_loader, val_loader = create_task1_dataloaders(
                train_csv=paths.get("train_csv"),
                train_volumes_dir=paths.get("train_volumes_dir"),
                val_csv=paths.get("val_csv"),
                val_volumes_dir=paths.get("val_volumes_dir"),
                data_cfg=data_cfg,
                ddp=args.ddp,
            )
            model = build_model(1, model_cfg)
            runner = Task1Runner(
                model=model,
                cfg=cfg,
                device=device,
                output_dir=paths["output_dir"],
                ddp=args.ddp,
                local_rank=local_rank,
            )
        elif task == 2:
            train_loader, val_loader = create_task2_dataloaders(
                train_csv=paths.get("train_csv"),
                train_volumes_dir=paths.get("train_volumes_dir"),
                val_csv=paths.get("val_csv"),
                val_volumes_dir=paths.get("val_volumes_dir"),
                data_cfg=data_cfg,
                ddp=args.ddp,
            )
            model = build_model(2, model_cfg)
            runner = Task2Runner(
                model=model,
                cfg=cfg,
                device=device,
                output_dir=paths["output_dir"],
                ddp=args.ddp,
                local_rank=local_rank,
            )
        else:
            raise ValueError(f"Unsupported task '{task}'.")

        if train_loader is None:
            raise ValueError("Training dataloader could not be created; check paths.train_csv.")
        runner.train(train_loader, val_loader)
    finally:
        if args.ddp:
            destroy_process_group()


if __name__ == "__main__":
    main()
