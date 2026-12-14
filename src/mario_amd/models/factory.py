"""Unified model factory for MARIO Task 1 and Task 2."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from .task1_model import Task1BiCrossModel
from .task2_model import Task2MILModel


def build_model(task: int, model_cfg: dict[str, Any]) -> nn.Module:
    """Instantiate the model architecture for Task 1 or Task 2 from a configuration mapping."""
    if task == 1:
        return Task1BiCrossModel(
            in_channels=model_cfg.get("in_chans", 3),
            num_classes=model_cfg.get("num_classes", 4),
            img_size=model_cfg.get("image_size", 224),
            use_auto_att=model_cfg.get("use_auto_att", False),
            num_auto_att_layers=model_cfg.get("num_auto_att_layers", 2),
            cross_att_type=model_cfg.get("cross_att_type", "bicross"),
            bicross_att_reduction=model_cfg.get("cross_att_reduction", "concat"),
            num_cross_att_layers=model_cfg.get("num_cross_att_layers", 1),
            final_proj=model_cfg.get("final_proj", "linear"),
            backbone=model_cfg.get("backbone", "retfound"),
            backbone_chkp=model_cfg.get("pretrained_backbone"),
        )
    if task == 2:
        return Task2MILModel(
            in_channels=model_cfg.get("in_chans", 3),
            num_classes=model_cfg.get("num_classes", 3),
            img_size=model_cfg.get("image_size", 224),
            use_auto_att=model_cfg.get("use_auto_att", False),
            feat_comb_mode=model_cfg.get("feat_comb_mode", "att"),
            backbone=model_cfg.get("backbone", "retfound"),
            backbone_chkp=model_cfg.get("pretrained_backbone"),
            use_mil_head=model_cfg.get("use_mil_head", True),
        )
    raise ValueError(f"Unsupported task '{task}'. Expected 1 or 2.")
