"""Non-destructive 3D OCT NIfTI volume construction utilities for Task 1 and Task 2."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


def _adjust_slice_list(images: list[str], target_slices: int) -> list[str]:
    """Pad (by repeating extreme slices) or center-crop a B-scan list to ``target_slices``."""
    num_slices = len(images)
    if target_slices == -1 or num_slices == target_slices:
        return images
    if num_slices < target_slices:
        slices_to_add = target_slices - num_slices
        add_start = slices_to_add // 2
        add_end = slices_to_add - add_start
        adjusted = [images[0]] * add_start + images + [images[-1]] * add_end
        assert len(adjusted) == target_slices
        return adjusted
    slices_to_remove = num_slices - target_slices
    remove_start = slices_to_remove // 2
    remove_end = slices_to_remove - remove_start
    adjusted = images[remove_start:-remove_end] if remove_end > 0 else images[remove_start:]
    assert len(adjusted) == target_slices
    return adjusted


def _stack_bscans(images_dir: Path, image_names: list[str]) -> np.ndarray:
    """Load ordered 2D grayscale B-scan PNGs and stack them into an (H, W, D) array."""
    first_img = np.array(Image.open(images_dir / image_names[0]).convert("L"))
    volume = np.zeros((first_img.shape[0], first_img.shape[1], len(image_names)), dtype=first_img.dtype)
    volume[:, :, 0] = first_img
    for idx, fname in enumerate(image_names[1:], start=1):
        volume[:, :, idx] = np.array(Image.open(images_dir / fname).convert("L"))
    return volume


def build_task1_volumes(
    metadata_csv: str | Path,
    images_dir: str | Path,
    output_dir: str | Path,
    output_csv: str | Path,
    target_slices: int = -1,
    skip_existing: bool = True,
) -> pd.DataFrame:
    """Build 3D NIfTI volumes and paired-volume metadata CSV for Task 1 without modifying inputs."""
    metadata_csv = Path(metadata_csv)
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    output_csv = Path(output_csv)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv(metadata_csv)
    if "id_patient" in df_all.columns:
        df_all = df_all.sort_values(by="id_patient")

    has_labels = "label" in df_all.columns

    # Save each unique acquisition volume once (from LOCALIZER_at_ti or LOCALIZER_at_ti+1).
    saved_fids: set[str] = set()
    for loc_col, img_col in (("LOCALIZER_at_ti", "image_at_ti"), ("LOCALIZER_at_ti+1", "image_at_ti+1")):
        for fid, group in tqdm(df_all.groupby(loc_col, sort=False), desc=f"Task 1 volumes ({loc_col})"):
            if fid in saved_fids:
                continue
            saved_fids.add(fid)
            out_nii = output_dir / f"{Path(fid).stem}.nii.gz"
            if skip_existing and out_nii.is_file():
                continue
            group_sorted = group.sort_values(by="BScan").drop_duplicates(subset=["BScan"])
            image_names = _adjust_slice_list(group_sorted[img_col].tolist(), target_slices)
            vol = _stack_bscans(images_dir, image_names)
            nib.save(nib.Nifti1Image(vol, np.eye(4)), str(out_nii))

    # Build paired-volume metadata table preserving exact ordered case IDs (and labels if available).
    rows: list[dict] = []
    pair_cols = ["LOCALIZER_at_ti", "LOCALIZER_at_ti+1"]
    for (fid_t0, fid_t1), group in df_all.groupby(pair_cols, sort=False):
        group_sorted = group.sort_values(by="BScan")
        first = group_sorted.iloc[0]
        record = {
            "id_patient": first["id_patient"] if "id_patient" in group_sorted.columns else None,
            "side_eye": first["side_eye"],
            "split_type": first["split_type"],
            "volume_ti": f"{Path(fid_t0).stem}.nii.gz",
            "volume_ti+1": f"{Path(fid_t1).stem}.nii.gz",
            "sex": first["sex"],
            "age_at_ti": first["age_at_ti"],
            "age_at_ti+1": first["age_at_ti+1"],
            "num_current_visit_at_i": first["num_current_visit_at_i"],
            "num_current_visit_at_i+1": first["num_current_visit_at_i+1"],
            "delta_t": first["delta_t"],
            "case": group_sorted["case"].tolist(),
        }
        if has_labels:
            record["label"] = group_sorted["label"].astype(int).tolist()
        rows.append(record)

    df_vols = pd.DataFrame(rows)
    df_vols.to_csv(output_csv, index=False)
    return df_vols


def build_task2_volumes(
    metadata_csv: str | Path,
    images_dir: str | Path,
    output_dir: str | Path,
    output_csv: str | Path,
    target_slices: int = 25,
    skip_existing: bool = True,
) -> pd.DataFrame:
    """Build fixed-size (default 25-slice) 3D NIfTI volumes and metadata CSV for Task 2."""
    metadata_csv = Path(metadata_csv)
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    output_csv = Path(output_csv)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv(metadata_csv)
    has_labels = "label" in df_all.columns

    rows: list[dict] = []
    for fid, group in tqdm(df_all.groupby("LOCALIZER", sort=False), desc="Task 2 volumes"):
        group_sorted = group.sort_values(by="BScan")
        vol_name = f"{Path(fid).stem}.nii.gz"
        out_nii = output_dir / vol_name

        if not (skip_existing and out_nii.is_file()):
            image_names = _adjust_slice_list(group_sorted["image"].tolist(), target_slices)
            vol = _stack_bscans(images_dir, image_names)
            nib.save(nib.Nifti1Image(vol, np.eye(4)), str(out_nii))

        first = group_sorted.iloc[0]
        record = {
            "id_patient": first["id_patient"] if "id_patient" in group_sorted.columns else None,
            "side_eye": first["side_eye"],
            "split_type": first["split_type"],
            "volume": vol_name,
            "sex": first["sex"],
            "age": first["age"],
            "num_current_visit": first["num_current_visit"],
        }
        if has_labels:
            record["label"] = int(first["label"])
        rows.append(record)

    df_vols = pd.DataFrame(rows)
    df_vols.to_csv(output_csv, index=False)
    return df_vols
