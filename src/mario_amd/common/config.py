"""Configuration loading, reproducibility seeding, and device resolution helpers."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from monai.utils import set_determinism


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a plain dictionary."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}, got {type(data).__name__}")
    return data


def seed_everything(seed: int = 100) -> None:
    """Set deterministic seeds across Python, NumPy, PyTorch, and MONAI."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_determinism(seed=seed)


def resolve_device(device: str | None = None) -> torch.device:
    """Resolve the requested PyTorch device without hardcoding GPU indices.

    If ``device`` is ``None`` or ``"auto"``, uses CUDA when available and CPU otherwise.
    For multi-GPU servers, prefer selecting the target GPU via
    ``CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<id>`` together with ``--device cuda``.
    """
    if device is None or device.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device '{device}' but CUDA is not available.")
    return resolved
