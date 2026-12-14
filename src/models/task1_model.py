"""Task 1 model: Bidirectional cross-attention over consecutive OCT B-scan windows."""

from __future__ import annotations

from logging import warning

import monai.networks.nets as nets
import torch
import torch.nn as nn

from .attention import AutoAttentionEncoder, BiCrossAttentionEncoder, CrossAttentionEncoder
from .vit import ViT, load_pretrained

RESNET_CONFIGS = {
    "resnet10": ("basic", [1, 1, 1, 1], "B", False),
    "resnet18": ("basic", [2, 2, 2, 2], "A", True),
    "resnet34": ("basic", [3, 4, 6, 3], "A", True),
    "resnet50": ("bottleneck", [3, 4, 6, 3], "B", False),
    "resnet101": ("bottleneck", [3, 4, 23, 3], "B", False),
    "resnet152": ("bottleneck", [3, 8, 36, 3], "B", False),
    "resnet200": ("bottleneck", [3, 24, 36, 3], "B", False),
}


class Task1BiCrossModel(nn.Module):
    """Longitudinal multi-slice model for MARIO Task 1 (evolution between consecutive OCT exams).

    Accepts two 5D tensors ``(B, N, C, H, W)`` representing ``N`` consecutive B-scans at visits
    ``t_i`` and ``t_{i+1}``, extracts per-slice features using a shared encoder (RETFound ViT-Large
    or ResNet50), applies bidirectional cross-attention across time steps, and predicts one class
    logit vector per B-scan pair ``(B * N, num_classes)``.

    Note:
        Submodule attribute names (``net``, ``auto_att``, ``layer_norm``, ``cross_att``,
        ``final_proj``, ``head``) are preserved for strict compatibility with trained checkpoints.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 4,
        img_size: int = 224,
        use_auto_att: bool = False,
        num_auto_att_layers: int = 2,
        cross_att_type: str = "bicross",
        bicross_att_reduction: str = "concat",
        num_cross_att_layers: int = 1,
        final_proj: str = "linear",
        backbone: str | nn.Module = "retfound",
        backbone_chkp: str | None = None,
        backbone_num_features: int | None = None,
    ) -> None:
        super().__init__()

        if num_classes <= 0:
            raise ValueError(f"Number of classes must be positive: {num_classes}")

        if isinstance(backbone, str) and backbone.lower() not in ("resnet50", "retfound"):
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.net, nfc = self._build_backbone(
            backbone=backbone,
            backbone_chkp=backbone_chkp,
            backbone_num_features=backbone_num_features,
            num_classes=num_classes,
            in_channels=in_channels,
            img_size=img_size,
        )
        self.auto_att = (
            AutoAttentionEncoder(nfc, num_heads=4, n_layers=num_auto_att_layers)
            if use_auto_att
            else None
        )
        self.layer_norm = nn.LayerNorm(nfc, eps=1e-6)

        if cross_att_type == "cross":
            self.cross_att: nn.Module = CrossAttentionEncoder(
                nfc, num_heads=4, n_layers=num_cross_att_layers
            )
        elif cross_att_type == "bicross":
            self.cross_att = BiCrossAttentionEncoder(
                nfc, nfc, nfc, num_cross_att_layers, bicross_att_reduction
            )
        else:
            raise ValueError(f"Unsupported cross-attention type: {cross_att_type}")

        if cross_att_type == "bicross" and bicross_att_reduction == "concat":
            nfc = nfc * 2

        if final_proj == "linear":
            self.final_proj: nn.Module = nn.Linear(nfc, num_classes)
            self.head: nn.Module = nn.Identity()
        elif final_proj == "lstm":
            self.final_proj = nn.LSTM(
                nfc, nfc, num_layers=2, batch_first=True, dropout=0.1, bidirectional=False
            )
        elif final_proj == "rnn":
            self.final_proj = nn.RNN(
                nfc, nfc, num_layers=1, batch_first=True, dropout=0.1, bidirectional=True
            )
            nfc = nfc * 2
        else:
            raise ValueError(f"Unsupported final projection: {final_proj}")

        for name, param in self.final_proj.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0)

        if final_proj != "linear":
            self.head = nn.Linear(nfc, num_classes)
            nn.init.xavier_uniform_(self.head.weight)
            nn.init.constant_(self.head.bias, 0)

    def _build_backbone(
        self,
        backbone: str | nn.Module,
        backbone_chkp: str | None,
        backbone_num_features: int | None,
        num_classes: int,
        in_channels: int,
        img_size: int,
    ) -> tuple[nn.Module, int]:
        if isinstance(backbone, str) and backbone.lower() == "resnet50":
            block, layers, shortcut_type, bias_downsample = RESNET_CONFIGS["resnet50"]
            net = nets.ResNet(
                block=block,
                layers=layers,
                block_inplanes=[64, 128, 256, 512],
                shortcut_type=shortcut_type,
                bias_downsample=bias_downsample,
                num_classes=num_classes,
                n_input_channels=in_channels,
                spatial_dims=2,
            )
            nfc = net.fc.in_features
            net.fc = nn.Identity()
            return net, nfc

        if isinstance(backbone, str) and backbone.lower() == "retfound":
            net = ViT(
                img_size=img_size,
                patch_size=16,
                embed_dim=1024,
                in_chans=in_channels,
                num_classes=num_classes,
                depth=24,
                num_heads=16,
                mlp_ratio=4,
            )
            if backbone_chkp is not None:
                load_pretrained(backbone_chkp, net)
            else:
                warning("No pretrained weights loaded for ViT OCT model")
            net.head = nn.Identity()

            for param in net.parameters():
                param.requires_grad = False
            for param in net.blocks.parameters():
                param.requires_grad = True
            return net, 1024

        if isinstance(backbone, nn.Module):
            if backbone_num_features is None:
                raise ValueError("backbone_num_features must be provided for a custom backbone.")
            return backbone, backbone_num_features

        raise ValueError(f"Unsupported backbone: {backbone}")

    def forward(self, x_0: torch.Tensor, x_1: torch.Tensor) -> torch.Tensor:
        sh_0 = x_0.shape
        sh_1 = x_1.shape

        x_0 = self.net(x_0.reshape(sh_0[0] * sh_0[1], sh_0[2], sh_0[3], sh_0[4]))
        x_1 = self.net(x_1.reshape(sh_1[0] * sh_1[1], sh_1[2], sh_1[3], sh_1[4]))

        x_0 = x_0.reshape(sh_0[0], sh_0[1], -1)
        x_1 = x_1.reshape(sh_1[0], sh_1[1], -1)

        if self.auto_att is not None:
            x_0 = self.auto_att(x_0)
            x_1 = self.auto_att(x_1)

        out = self.cross_att(x_0, x_1)

        if isinstance(self.final_proj, (nn.LSTM, nn.RNN)):
            out, _ = self.final_proj(out)
        else:
            out = self.final_proj(out)

        out = self.head(out)
        return out.reshape(sh_0[0] * sh_0[1], -1)
