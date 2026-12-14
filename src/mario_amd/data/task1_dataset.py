"""Dataset and DataLoader builders for MARIO Task 1 (paired longitudinal OCT volumes)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from monai.data import CSVDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from .transforms import build_oct_transforms


def _parse_list_col(val: Any) -> list[int]:
    if isinstance(val, list):
        return val
    return list(ast.literal_eval(str(val)))


def _prepare_task1_df(csv_path: str | Path, volumes_dir: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    volumes_dir = Path(volumes_dir)

    if "case" in df.columns:
        df["case"] = df["case"].apply(_parse_list_col)
    if "label" in df.columns:
        df["label"] = df["label"].apply(_parse_list_col)

    df["oct_t0"] = df["volume_ti"].apply(lambda x: str(volumes_dir / str(x)))
    df["oct_t1"] = df["volume_ti+1"].apply(lambda x: str(volumes_dir / str(x)))

    if "sex" in df.columns:
        df["sex"], _ = df["sex"].factorize()
    if "side_eye" in df.columns:
        df["side_eye"], _ = df["side_eye"].factorize()

    if "age_at_ti" in df.columns:
        df["age_at_ti"] = (df["age_at_ti"] - 40.0) / 60.0
    if "age_at_ti+1" in df.columns:
        df["age_at_ti+1"] = (df["age_at_ti+1"] - 40.0) / 60.0
    if "num_current_visit_at_i" in df.columns:
        df["num_current_visit_at_i"] = (df["num_current_visit_at_i"] - 1.0) / 14.0
    if "num_current_visit_at_i+1" in df.columns:
        df["num_current_visit_at_i+1"] = (df["num_current_visit_at_i+1"] - 1.0) / 14.0
    if "delta_t" in df.columns:
        df["delta_t"] = (df["delta_t"] - 3.0) / 1620.0

    return df


def create_task1_dataloaders(
    train_csv: str | Path | None,
    train_volumes_dir: str | Path | None,
    val_csv: str | Path | None,
    val_volumes_dir: str | Path | None,
    data_cfg: dict[str, Any],
    ddp: bool = False,
) -> tuple[DataLoader | None, DataLoader | None]:
    """Create training and validation dataloaders for Task 1."""
    image_size = data_cfg.get("image_size", 224)
    in_chans = data_cfg.get("in_chans", 3)
    normalize_data = data_cfg.get("normalize_data", True)
    n_slices = data_cfg.get("n_slices", 5)
    batch_size = data_cfg.get("batch_size", 4)
    num_workers = data_cfg.get("num_workers", 4)
    pin_memory = torch.cuda.is_available() and not ddp
    persistent_workers = num_workers > 0 and not ddp

    train_loader: DataLoader | None = None
    val_loader: DataLoader | None = None

    if train_csv is not None and train_volumes_dir is not None:
        train_df = _prepare_task1_df(train_csv, train_volumes_dir)
        train_tf = build_oct_transforms(
            keys=["oct_t0", "oct_t1"],
            image_size=image_size,
            in_chans=in_chans,
            normalize_data=normalize_data,
            is_train=True,
            n_slices=n_slices,
            include_label=True,
        )
        train_ds = CSVDataset(src=train_df, col_names=["oct_t0", "oct_t1", "label"], transform=train_tf)
        sampler = DistributedSampler(train_ds) if ddp else None
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=(sampler is None),
            sampler=sampler,
            drop_last=len(train_ds) >= batch_size,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )

    if val_csv is not None and val_volumes_dir is not None:
        val_df = _prepare_task1_df(val_csv, val_volumes_dir)
        val_tf = build_oct_transforms(
            keys=["oct_t0", "oct_t1"],
            image_size=image_size,
            in_chans=in_chans,
            normalize_data=normalize_data,
            is_train=False,
            include_label=True,
        )
        val_cols = ["oct_t0", "oct_t1", "label"]
        if "case" in val_df.columns:
            val_cols.append("case")
        val_ds = CSVDataset(src=val_df, col_names=val_cols, transform=val_tf)
        val_sampler = DistributedSampler(val_ds, shuffle=False) if ddp else None
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            num_workers=num_workers,
            shuffle=False,
            sampler=val_sampler,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )

    return train_loader, val_loader


def create_task1_inference_loader(
    volumes_csv: str | Path,
    volumes_dir: str | Path,
    data_cfg: dict[str, Any],
) -> DataLoader:
    """Create the inference DataLoader for Task 1 paired OCT volumes."""
    inf_df = _prepare_task1_df(volumes_csv, volumes_dir)
    inf_tf = build_oct_transforms(
        keys=["oct_t0", "oct_t1"],
        image_size=data_cfg.get("image_size", 224),
        in_chans=data_cfg.get("in_chans", 3),
        normalize_data=data_cfg.get("normalize_data", True),
        is_train=False,
        include_label=False,
    )
    inf_ds = CSVDataset(
        src=inf_df,
        col_names=["oct_t0", "oct_t1", "case"],
        transform=inf_tf,
    )
    num_workers = data_cfg.get("num_workers", 4)
    return DataLoader(
        inf_ds,
        batch_size=1,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
