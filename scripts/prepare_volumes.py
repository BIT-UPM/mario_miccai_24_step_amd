#!/usr/bin/env python3
"""CLI utility to construct 3D OCT NIfTI volumes and 3D metadata CSVs from 2D B-scans."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mario_amd.common.volumes import build_task1_volumes, build_task2_volumes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build 3D OCT NIfTI volumes and volume-level metadata CSVs from 2D B-scan PNGs."
    )
    parser.add_argument("--task", type=int, choices=[1, 2], required=True, help="MARIO task number (1 or 2).")
    parser.add_argument("--metadata-csv", type=Path, required=True, help="Input 2D metadata CSV path.")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory containing 2D B-scan PNGs.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write 3D NIfTI volumes.")
    parser.add_argument("--output-csv", type=Path, required=True, help="Path to write volume-level CSV.")
    parser.add_argument(
        "--target-slices",
        type=int,
        default=None,
        help="Target number of slices per volume (-1 for original length; default: -1 for Task 1, 25 for Task 2).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute and overwrite existing NIfTI volumes if present.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    skip_existing = not args.overwrite
    if args.task == 1:
        target_slices = -1 if args.target_slices is None else args.target_slices
        df_vols = build_task1_volumes(
            metadata_csv=args.metadata_csv,
            images_dir=args.images_dir,
            output_dir=args.output_dir,
            output_csv=args.output_csv,
            target_slices=target_slices,
            skip_existing=skip_existing,
        )
    else:
        target_slices = 25 if args.target_slices is None else args.target_slices
        df_vols = build_task2_volumes(
            metadata_csv=args.metadata_csv,
            images_dir=args.images_dir,
            output_dir=args.output_dir,
            output_csv=args.output_csv,
            target_slices=target_slices,
            skip_existing=skip_existing,
        )
    print(f"[INFO] Prepared {len(df_vols)} volume records -> {args.output_csv}")


if __name__ == "__main__":
    main()
