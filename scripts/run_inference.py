#!/usr/bin/env python3
"""Unified inference and case-level evaluation CLI for MARIO Task 1 and Task 2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mario_amd.common.config import load_yaml_config, resolve_device, seed_everything
from mario_amd.common.metrics import evaluate_predictions_df
from mario_amd.common.volumes import build_task1_volumes, build_task2_volumes
from mario_amd.data import create_task1_inference_loader, create_task2_inference_loader
from mario_amd.engine import Task1Runner, Task2Runner
from mario_amd.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MARIO Task 1 or Task 2 inference and compute case-level evaluation metrics."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML inference configuration.")
    parser.add_argument("--metadata-csv", type=Path, default=None, help="2D case-level metadata CSV path.")
    parser.add_argument("--volumes-csv", type=Path, default=None, help="Pre-built 3D volume metadata CSV path.")
    parser.add_argument("--volumes-dir", type=Path, default=None, help="Directory containing 3D NIfTI volumes.")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Directory containing 2D B-scan PNGs (used if --build-volumes is enabled).",
    )
    parser.add_argument(
        "--build-volumes",
        action="store_true",
        help="Construct 3D NIfTI volumes and 3D CSV from 2D PNGs into --scratch-dir before inference.",
    )
    parser.add_argument("--scratch-dir", type=Path, default=None, help="Scratch directory for generated volumes.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to trained model checkpoint (.pt).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to save predictions and metrics.")
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=None,
        help="Optional explicit output path for the metrics JSON file.",
    )
    parser.add_argument(
        "--predictions-csv",
        type=Path,
        default=None,
        help="Optional explicit output path for the case-level predictions CSV file.",
    )
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g., auto, cuda, cpu).")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader worker count.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument(
        "--skip-metrics",
        action="store_true",
        help="Skip metric calculation (e.g., when ground-truth labels are not present).",
    )
    return parser.parse_args()


def _resolve_volumes(
    task: int,
    metadata_csv: Path,
    volumes_csv: Path | None,
    volumes_dir: Path | None,
    images_dir: Path | None,
    scratch_dir: Path,
    build_volumes: bool,
    target_slices: int,
) -> tuple[Path, Path]:
    if not build_volumes and volumes_csv is not None and volumes_dir is not None:
        if volumes_csv.is_file() and volumes_dir.is_dir():
            return volumes_csv, volumes_dir

    if images_dir is None or not images_dir.is_dir():
        raise FileNotFoundError(
            "Pre-built volumes were not found and a valid --images-dir was not provided to build them."
        )

    out_vol_dir = scratch_dir / "volumes"
    out_vol_csv = scratch_dir / f"task{task}_volumes.csv"
    print(f"[INFO] Building Task {task} 3D NIfTI volumes into {out_vol_dir} ...")
    if task == 1:
        build_task1_volumes(
            metadata_csv=metadata_csv,
            images_dir=images_dir,
            output_dir=out_vol_dir,
            output_csv=out_vol_csv,
            target_slices=-1,
            skip_existing=True,
        )
    else:
        build_task2_volumes(
            metadata_csv=metadata_csv,
            images_dir=images_dir,
            output_dir=out_vol_dir,
            output_csv=out_vol_csv,
            target_slices=target_slices,
            skip_existing=True,
        )
    return out_vol_csv, out_vol_dir


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    task = int(cfg["task"])

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 100))
    seed_everything(seed)

    paths = cfg.get("paths", {})
    data_cfg = dict(cfg.get("data", {}))
    model_cfg = dict(cfg.get("model", {}))

    if args.num_workers is not None:
        data_cfg["num_workers"] = args.num_workers

    metadata_csv = Path(args.metadata_csv or paths["metadata_csv"])
    volumes_csv = Path(args.volumes_csv or paths["volumes_csv"]) if (args.volumes_csv or paths.get("volumes_csv")) else None
    volumes_dir = Path(args.volumes_dir or paths["volumes_dir"]) if (args.volumes_dir or paths.get("volumes_dir")) else None
    images_dir = Path(args.images_dir or paths["images_dir"]) if (args.images_dir or paths.get("images_dir")) else None
    scratch_dir = Path(args.scratch_dir or paths.get("scratch_dir", f"scratch/task{task}_volumes"))
    checkpoint = Path(args.checkpoint or paths["checkpoint"])
    output_dir = Path(args.output_dir or paths["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device or cfg.get("device", "auto"))
    print(f"[INFO] Running Task {task} inference on device={device} (seed={seed})")
    print(f"[INFO] Checkpoint: {checkpoint}")
    print(f"[INFO] Metadata CSV: {metadata_csv}")

    resolved_volumes_csv, resolved_volumes_dir = _resolve_volumes(
        task=task,
        metadata_csv=metadata_csv,
        volumes_csv=volumes_csv,
        volumes_dir=volumes_dir,
        images_dir=images_dir,
        scratch_dir=scratch_dir,
        build_volumes=args.build_volumes,
        target_slices=int(data_cfg.get("n_slices", 25 if task == 2 else -1)),
    )
    print(f"[INFO] Volumes CSV: {resolved_volumes_csv}")
    print(f"[INFO] Volumes Dir: {resolved_volumes_dir}")

    model = build_model(task, model_cfg)
    metadata_2d_df = pd.read_csv(metadata_csv)

    if task == 1:
        inf_loader = create_task1_inference_loader(resolved_volumes_csv, resolved_volumes_dir, data_cfg)
        runner = Task1Runner(model=model, cfg=cfg, device=device, output_dir=output_dir)
        runner.load_checkpoint(checkpoint, strict=True)
        predictions_df = runner.predict(
            inf_loader=inf_loader,
            n_slice_inference=bool(data_cfg.get("n_slice_inference", True)),
            n_slices=int(data_cfg.get("n_slices", 5)),
        )
    elif task == 2:
        inf_loader = create_task2_inference_loader(resolved_volumes_csv, resolved_volumes_dir, data_cfg)
        runner = Task2Runner(model=model, cfg=cfg, device=device, output_dir=output_dir)
        runner.load_checkpoint(checkpoint, strict=True)
        volume_preds_df = runner.predict_volumes(inf_loader=inf_loader)
        volume_preds_df.to_csv(output_dir / "task2_volume_predictions.csv", index=False)
        predictions_df = runner.expand_volume_predictions_to_cases(volume_preds_df, metadata_2d_df)
    else:
        raise ValueError(f"Unsupported task '{task}'. Expected 1 or 2.")

    predictions_path = args.predictions_csv or (output_dir / f"task{task}_predictions.csv")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(predictions_path, index=False)
    print(f"[INFO] Saved {len(predictions_df)} case-level predictions -> {predictions_path}")

    if not args.skip_metrics and "label" in metadata_2d_df.columns:
        metrics = evaluate_predictions_df(
            df_solution=metadata_2d_df,
            df_prediction=predictions_df,
            task=task,
            include_confusion_matrix=True,
        )
        payload = {
            "task": task,
            "split": str(metadata_2d_df["split_type"].iloc[0]) if "split_type" in metadata_2d_df.columns else "unknown",
            "metadata_csv": metadata_csv.name,
            "checkpoint": checkpoint.name,
            "metrics": metrics,
        }
        metrics_path = args.metrics_json or (output_dir / f"task{task}_metrics.json")
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with metrics_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"[INFO] Saved case-level metrics -> {metrics_path}")
        print(json.dumps(metrics, indent=2))
    elif not args.skip_metrics:
        print("[WARN] Column 'label' not found in metadata CSV; skipping metric evaluation.")


if __name__ == "__main__":
    main()
