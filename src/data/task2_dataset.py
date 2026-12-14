"""Dataset and DataLoader builders for MARIO Task 2 (single-visit OCT volumes)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from monai.data import CSVDataset, DataLoader
from torch.utils.data import WeightedRandomSampler
from torch.utils.data.distributed import DistributedSampler

from .transforms import build_oct_transforms


def _extract_volume_label(value: Any) -> int:
    if isinstance(value, list):
        return int(value[0])
    if isinstance(value, str) and value.strip().startswith("["):
        return int(ast.literal_eval(value)[0])
    return int(float(value))


def _prepare_task2_df(csv_path: str | Path, volumes_dir: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    volumes_dir = Path(volumes_dir)

    df["oct"] = df["volume"].apply(lambda x: str(volumes_dir / str(x)))
    df["volume_name"] = df["volume"].astype(str)

    if "label" in df.columns:
        df["label"] = df["label"].apply(_extract_volume_label)
    elif "labels" in df.columns:
        df["label"] = df["labels"].apply(_extract_volume_label)

    if "sex" in df.columns:
        df["sex"], _ = df["sex"].factorize()
    if "side_eye" in df.columns:
        df["side_eye"], _ = df["side_eye"].factorize()
    if "age" in df.columns:
        df["age"] = (df["age"] - 40.0) / 60.0
    if "num_current_visit" in df.columns:
        df["num_current_visit"] = (df["num_current_visit"] - 1.0) / 14.0

    return df


def create_task2_dataloaders(
    train_csv: str | Path | None,
    train_volumes_dir: str | Path | None,
    val_csv: str | Path | None,
    val_volumes_dir: str | Path | None,
    data_cfg: dict[str, Any],
    ddp: bool = False,
) -> tuple[DataLoader | None, DataLoader | None]:
    """Create training and validation dataloaders for Task 2."""
    image_size = data_cfg.get("image_size", 224)
    in_chans = data_cfg.get("in_chans", 3)
    normalize_data = data_cfg.get("normalize_data", True)
    batch_size = data_cfg.get("batch_size", 4)
    num_workers = data_cfg.get("num_workers", 4)
    weighted_sampler = data_cfg.get("weighted_sampler", True)
    pin_memory = torch.cuda.is_available() and not ddp
    persistent_workers = num_workers > 0 and not ddp

    train_loader: DataLoader | None = None
    val_loader: DataLoader | None = None

    if train_csv is not None and train_volumes_dir is not None:
        train_df = _prepare_task2_df(train_csv, train_volumes_dir)
        train_tf = build_oct_transforms(
            keys=["oct"],
            image_size=image_size,
            in_chans=in_chans,
            normalize_data=normalize_data,
            is_train=True,
            n_slices=-1,
            include_label=True,
        )
        train_ds = CSVDataset(src=train_df, col_names=["oct", "label"], transform=train_tf)

        if ddp:
            sampler = DistributedSampler(train_ds)
        elif weighted_sampler:
            labels = train_df["label"]
            counts = labels.value_counts().to_dict()
            total = len(train_df)
            class_weights = {cls: total / count for cls, count in counts.items()}
            sample_weights = labels.map(class_weights).values
            sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        else:
            sampler = None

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
        val_df = _prepare_task2_df(val_csv, val_volumes_dir)
        val_tf = build_oct_transforms(
            keys=["oct"],
            image_size=image_size,
            in_chans=in_chans,
            normalize_data=normalize_data,
            is_train=False,
            include_label=True,
        )
        val_ds = CSVDataset(
            src=val_df, col_names=["oct", "label", "volume_name"], transform=val_tf
        )
        val_sampler = DistributedSampler(val_ds, shuffle=False) if ddp else None
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            sampler=val_sampler,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )

    return train_loader, val_loader


def create_task2_inference_loader(
    volumes_csv: str | Path,
    volumes_dir: str | Path,
    data_cfg: dict[str, Any],
) -> DataLoader:
    """Create the inference DataLoader for Task 2 OCT volumes."""
    inf_df = _prepare_task2_df(volumes_csv, volumes_dir)
    inf_tf = build_oct_transforms(
        keys=["oct"],
        image_size=data_cfg.get("image_size", 224),
        in_chans=data_cfg.get("in_chans", 3),
        normalize_data=data_cfg.get("normalize_data", True),
        is_train=False,
        include_label=False,
    )
    inf_ds = CSVDataset(
        src=inf_df,
        col_names=["oct", "volume_name"],
        transform=inf_tf,
    )
    num_workers = data_cfg.get("num_workers", 4)
    return DataLoader(
        inf_ds,
        batch_size=data_cfg.get("batch_size", 1),
        num_workers=num_workers,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
