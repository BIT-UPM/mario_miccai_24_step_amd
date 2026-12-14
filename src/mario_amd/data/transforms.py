"""Shared MONAI OCT preprocessing and augmentation pipelines."""

from __future__ import annotations

import random
from typing import Sequence

import monai.transforms as T
import torch

OCT_MEAN = 0.1749
OCT_STD = 0.2208
FUNDUS_MEAN = (0.4930, 0.4930, 0.4930)
FUNDUS_STD = (0.2224, 0.2224, 0.2224)


class SelectNSlicesd(T.MapTransform):
    """Selects ``n_bscans`` consecutive random B-scans from paired OCT volumes and their labels."""

    def __init__(self, keys: Sequence[str], n_bscans: int) -> None:
        super().__init__(keys)
        self.n_bscans = n_bscans

    def __call__(self, data: dict) -> dict:
        d = dict(data)
        n_slices = d[self.keys[0]].shape[-1]
        if n_slices < self.n_bscans:
            raise ValueError(
                f"Volume has {n_slices} slices, fewer than requested n_bscans={self.n_bscans}."
            )
        start_idx = random.randint(0, n_slices - self.n_bscans)
        end_idx = start_idx + self.n_bscans
        for key in self.keys:
            d[key] = d[key][:, :, :, start_idx:end_idx]
        if "label" in d:
            d["label"] = d["label"][start_idx:end_idx]
        return d


def grayscale_to_rgb(tensor: torch.Tensor) -> torch.Tensor:
    """Repeat a single-channel 4D slice stack ``(D, 1, H, W)`` to 3 RGB channels ``(D, 3, H, W)``."""
    if tensor.ndim != 4 or tensor.shape[1] != 1:
        raise ValueError(f"Expected shape (D, 1, H, W), got {tuple(tensor.shape)}")
    return tensor.expand(-1, 3, -1, -1)


def build_oct_transforms(
    keys: Sequence[str],
    image_size: int = 224,
    in_chans: int = 3,
    normalize_data: bool = True,
    is_train: bool = False,
    n_slices: int = -1,
    include_label: bool = True,
) -> T.Compose:
    """Build deterministic preprocessing (and optional training augmentation) transforms."""
    key_list = list(keys)
    steps: list = [
        T.LoadImaged(keys=key_list, ensure_channel_first=True, image_only=True),
    ]
    if is_train and n_slices != -1:
        steps.append(SelectNSlicesd(keys=key_list, n_bscans=n_slices))

    steps.extend(
        [
            T.ScaleIntensityd(keys=key_list),
            T.Resized(keys=key_list, spatial_size=(image_size, image_size, -1), mode="bilinear"),
            (
                T.NormalizeIntensityd(keys=key_list, subtrahend=OCT_MEAN, divisor=OCT_STD)
                if normalize_data
                else T.Identityd(keys=key_list)
            ),
        ]
    )

    if include_label:
        steps.append(T.EnsureTyped(keys=["label"], dtype=torch.long))

    if is_train:
        steps.extend(
            [
                T.RandFlipd(keys=key_list, spatial_axis=[0], prob=0.5),
                T.RandFlipd(keys=key_list, spatial_axis=[1], prob=0.5),
                T.RandFlipd(keys=key_list, spatial_axis=[2], prob=0.5),
                T.RandScaleIntensityd(keys=key_list, factors=0.2, prob=1.0),
                T.RandGaussianNoised(keys=key_list, prob=0.5),
            ]
        )

    steps.extend(
        [
            T.Transposed(keys=key_list, indices=[3, 0, 1, 2]),
            (
                T.Lambdad(keys=key_list, func=grayscale_to_rgb)
                if in_chans == 3
                else T.Identityd(keys=key_list)
            ),
        ]
    )

    return T.Compose(steps)
