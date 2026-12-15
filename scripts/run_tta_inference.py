#!/usr/bin/env python3
"""Run clean + stochastic TTA inference for MARIO Task 1 or Task 2 and persist raw probability/uncertainty artifacts."""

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

from src.analysis.tta import TTAConfig, run_task1_tta_inference, run_task2_tta_inference
from src.analysis.uncertainty import compute_case_uncertainty_metrics
from src.common.config import load_yaml_config, resolve_device, seed_everything
from src.common.metrics import evaluate_predictions_df
from src.data import create_task1_inference_loader, create_task2_inference_loader
from src.engine import Task1Runner, Task2Runner
from src.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run deterministic + stochastic TTA inference and save logits, probabilities, and uncertainties."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to TTA YAML config.")
    parser.add_argument("--metadata-csv", type=Path, default=None, help="2D case-level metadata CSV.")
    parser.add_argument("--volumes-csv", type=Path, default=None, help="3D volume metadata CSV.")
    parser.add_argument("--volumes-dir", type=Path, default=None, help="Directory with 3D NIfTI volumes.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Trained model checkpoint (.pt).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for TTA artifacts.")
    parser.add_argument("--n-passes", type=int, default=None, help="Override total TTA passes (incl. clean pass 0).")
    parser.add_argument("--max-volumes", type=int, default=None, help="Optional volume cap for fast smoke tests.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader workers.")
    parser.add_argument("--device", type=str, default=None, help="Device override (auto, cuda, cpu).")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    return parser.parse_args()


def _build_enriched_case_csv(
    cases: np.ndarray,
    probs_clean: np.ndarray,
    probs_tta_mean: np.ndarray,
    probs_tta: np.ndarray,
    unc: dict[str, np.ndarray],
) -> pd.DataFrame:
    n_classes = probs_clean.shape[1]
    probs_std = probs_tta.std(axis=1, ddof=0)
    data: dict[str, np.ndarray] = {
        "case": cases,
        "pred_clean": unc["pred_clean"],
        "pred_tta": unc["pred_tta"],
    }
    for c in range(n_classes):
        data[f"prob_clean_c{c}"] = probs_clean[:, c]
    for c in range(n_classes):
        data[f"prob_tta_c{c}"] = probs_tta_mean[:, c]
    for c in range(n_classes):
        data[f"prob_std_c{c}"] = probs_std[:, c]

    for key in (
        "conf_clean",
        "margin_clean",
        "conf_tta",
        "margin_tta",
        "predictive_entropy",
        "predictive_entropy_norm",
        "aleatoric_entropy",
        "epistemic_mi",
        "pred_class_std",
        "mean_class_std",
        "tta_agreement",
        "tta_flip_rate_vs_clean",
    ):
        data[key] = unc[key]

    return pd.DataFrame(data)


def main() -> None:
    t_start = time.time()
    args = parse_args()
    cfg = load_yaml_config(args.config)
    task = int(cfg["task"])

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 100))
    seed_everything(seed)

    paths = cfg.get("paths", {})
    data_cfg = dict(cfg.get("data", {}))
    model_cfg = dict(cfg.get("model", {}))
    tta_raw = dict(cfg.get("tta", {}))

    if args.num_workers is not None:
        data_cfg["num_workers"] = args.num_workers

    tta_cfg = TTAConfig(
        n_passes=int(args.n_passes if args.n_passes is not None else tta_raw.get("n_passes", 16)),
        hflip_prob=float(tta_raw.get("hflip_prob", 0.5)),
        intensity_scale_factor=float(tta_raw.get("intensity_scale_factor", 0.2)),
        gaussian_noise_prob=float(tta_raw.get("gaussian_noise_prob", 0.5)),
        gaussian_noise_std=float(tta_raw.get("gaussian_noise_std", 0.1)),
        seed=int(args.seed if args.seed is not None else tta_raw.get("seed", seed)),
    )

    metadata_csv = Path(args.metadata_csv or paths["metadata_csv"])
    volumes_csv = Path(args.volumes_csv or paths["volumes_csv"])
    volumes_dir = Path(args.volumes_dir or paths["volumes_dir"])
    checkpoint = Path(args.checkpoint or paths["checkpoint"])
    output_dir = Path(args.output_dir or paths["tta_output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device or cfg.get("device", "auto"))
    print(f"[INFO] Task {task} TTA inference on device={device}, passes={tta_cfg.n_passes}, seed={tta_cfg.seed}")

    metadata_2d_df = pd.read_csv(metadata_csv)
    model = build_model(task, model_cfg)

    if task == 1:
        inf_loader = create_task1_inference_loader(volumes_csv, volumes_dir, data_cfg)
        runner = Task1Runner(model=model, cfg=cfg, device=device, output_dir=output_dir)
        runner.load_checkpoint(checkpoint, strict=True)
        out = run_task1_tta_inference(
            runner=runner,
            inf_loader=inf_loader,
            tta_cfg=tta_cfg,
            n_slice_inference=bool(data_cfg.get("n_slice_inference", True)),
            n_slices=int(data_cfg.get("n_slices", 5)),
            max_volumes=args.max_volumes,
        )
    elif task == 2:
        inf_loader = create_task2_inference_loader(volumes_csv, volumes_dir, data_cfg)
        runner = Task2Runner(model=model, cfg=cfg, device=device, output_dir=output_dir)
        runner.load_checkpoint(checkpoint, strict=True)
        out = run_task2_tta_inference(
            runner=runner,
            inf_loader=inf_loader,
            metadata_2d_df=metadata_2d_df,
            tta_cfg=tta_cfg,
            max_volumes=args.max_volumes,
        )
    else:
        raise ValueError(f"Unsupported task '{task}'. Expected 1 or 2.")

    unc = compute_case_uncertainty_metrics(out["probs_tta"])
    case_df = _build_enriched_case_csv(
        cases=out["cases"],
        probs_clean=out["probs_clean"],
        probs_tta_mean=out["probs_tta_mean"],
        probs_tta=out["probs_tta"],
        unc=unc,
    )

    csv_path = output_dir / f"task{task}_tta_predictions.csv"
    case_df.to_csv(csv_path, index=False)

    npz_payload = {
        "cases": out["cases"],
        "logits_tta": out["logits_tta"],
        "probs_tta": out["probs_tta"],
        "probs_clean": out["probs_clean"],
        "probs_tta_mean": out["probs_tta_mean"],
    }
    if task == 2:
        npz_payload.update(
            {
                "volume_localizers": out["volume_localizers"],
                "volume_logits_tta": out["volume_logits_tta"],
                "volume_probs_tta": out["volume_probs_tta"],
                "volume_probs_clean": out["volume_probs_clean"],
                "volume_probs_tta_mean": out["volume_probs_tta_mean"],
                "volume_attention_clean": out["volume_attention_clean"],
            }
        )
    npz_path = output_dir / f"task{task}_tta_raw.npz"
    np.savez_compressed(npz_path, **npz_payload)

    run_meta: dict = {
        "task": task,
        "checkpoint": checkpoint.name,
        "metadata_csv": metadata_csv.name,
        "n_cases": int(len(out["cases"])),
        "tta_config": {
            "n_passes": tta_cfg.n_passes,
            "hflip_prob": tta_cfg.hflip_prob,
            "intensity_scale_factor": tta_cfg.intensity_scale_factor,
            "gaussian_noise_prob": tta_cfg.gaussian_noise_prob,
            "gaussian_noise_std": tta_cfg.gaussian_noise_std,
            "seed": tta_cfg.seed,
        },
        "elapsed_seconds": round(time.time() - t_start, 2),
    }

    if args.max_volumes is None and "label" in metadata_2d_df.columns:
        clean_metrics = evaluate_predictions_df(
            metadata_2d_df,
            pd.DataFrame({"case": case_df["case"], "prediction": case_df["pred_clean"]}),
            task=task,
            include_confusion_matrix=True,
        )
        tta_metrics = evaluate_predictions_df(
            metadata_2d_df,
            pd.DataFrame({"case": case_df["case"], "prediction": case_df["pred_tta"]}),
            task=task,
            include_confusion_matrix=True,
        )
        run_meta["metrics_clean"] = clean_metrics
        run_meta["metrics_tta"] = tta_metrics
        print(f"[INFO] Task {task} Clean Mean_metric = {clean_metrics['Mean_metric']:.4f} | TTA Mean_metric = {tta_metrics['Mean_metric']:.4f}")

    meta_path = output_dir / f"task{task}_tta_run_meta.json"
    meta_path.write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    print(f"[INFO] Saved TTA outputs -> {csv_path}, {npz_path}, {meta_path}")


if __name__ == "__main__":
    main()
