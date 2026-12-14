"""Task 2 model: Attention-based Multiple Instance Learning (MIL) over OCT volumes."""

from __future__ import annotations

from logging import warning
from typing import cast

import monai.networks.nets as nets
import torch
import torch.nn as nn

from .attention import AutoAttentionEncoder
from .task1_model import RESNET_CONFIGS
from .vit import ViT, load_pretrained


class Task2MILModel(nn.Module):
    """Attention-based MIL model for MARIO Task 2 (3-month AMD evolution prediction).

    Accepts a 5D tensor ``(B, N, C, H, W)`` representing ``N`` B-scans from a single OCT volume
    (default ``N=25``), extracts per-slice features via RETFound ViT-Large (or ResNet50), computes
    slice-level attention weights via a Tanh-MLP + Softmax head, aggregates features into a single
    volume representation (when ``use_mil_head=True``), and predicts volume-level logits ``(B, C)``.

    Note:
        Submodule attribute names (``attention``, ``transformer``, ``myfc``, ``net``, ``auto_att``)
        are preserved for strict compatibility with trained checkpoints.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 3,
        img_size: int = 224,
        use_auto_att: bool = False,
        feat_comb_mode: str = "att",
        backbone: str | nn.Module = "retfound",
        backbone_chkp: str | None = None,
        backbone_num_features: int | None = None,
        trans_blocks: int = 4,
        trans_dropout: float = 0.1,
        use_mil_head: bool = True,
    ) -> None:
        super().__init__()

        if num_classes <= 0:
            raise ValueError(f"Number of classes must be positive: {num_classes}")

        if feat_comb_mode.lower() not in ("att", "att_trans", "att_trans_pyramid"):
            raise ValueError(f"Unsupported feat_comb_mode: {feat_comb_mode}")

        if isinstance(backbone, str) and backbone.lower() not in ("resnet50", "retfound"):
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.feat_comb_mode = feat_comb_mode.lower()
        self.use_auto_att = use_auto_att
        self.use_mil_head = use_mil_head
        self.attention: nn.Module = nn.Sequential()
        self.transformer: nn.Module | None = None
        self.extra_outputs: dict[str, torch.Tensor] = {}

        net, nfc = self._build_backbone(
            backbone=backbone,
            backbone_chkp=backbone_chkp,
            backbone_num_features=backbone_num_features,
            num_classes=num_classes,
            in_channels=in_channels,
            img_size=img_size,
        )

        if backbone != "resnet50" and self.feat_comb_mode == "att_trans_pyramid":
            raise ValueError("att_trans_pyramid mode is only supported with resnet50 backbone.")

        if self.use_auto_att:
            self.auto_att = AutoAttentionEncoder(embed_dim=nfc, num_heads=8, n_layers=1)

        if self.feat_comb_mode == "att":
            self.attention = nn.Sequential(nn.Linear(nfc, 2048), nn.Tanh(), nn.Linear(2048, 1))
        elif self.feat_comb_mode == "att_trans":
            layer = nn.TransformerEncoderLayer(d_model=nfc, nhead=8, dropout=trans_dropout)
            self.transformer = nn.TransformerEncoder(layer, num_layers=trans_blocks)
            self.attention = nn.Sequential(nn.Linear(nfc, 2048), nn.Tanh(), nn.Linear(2048, 1))
        elif self.feat_comb_mode == "att_trans_pyramid":
            self.transformer = nn.ModuleList(
                [
                    nn.TransformerEncoder(
                        nn.TransformerEncoderLayer(d_model=256, nhead=8, dropout=trans_dropout),
                        num_layers=trans_blocks,
                    ),
                    nn.Sequential(
                        nn.Linear(768, 256),
                        nn.TransformerEncoder(
                            nn.TransformerEncoderLayer(d_model=256, nhead=8, dropout=trans_dropout),
                            num_layers=trans_blocks,
                        ),
                    ),
                    nn.Sequential(
                        nn.Linear(1280, 256),
                        nn.TransformerEncoder(
                            nn.TransformerEncoderLayer(d_model=256, nhead=8, dropout=trans_dropout),
                            num_layers=trans_blocks,
                        ),
                    ),
                    nn.TransformerEncoder(
                        nn.TransformerEncoderLayer(d_model=2304, nhead=8, dropout=trans_dropout),
                        num_layers=trans_blocks,
                    ),
                ]
            )
            nfc = nfc + 256
            self.attention = nn.Sequential(nn.Linear(nfc, 2048), nn.Tanh(), nn.Linear(2048, 1))

        self.myfc = nn.Linear(nfc, num_classes)
        self.net = net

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

            if self.feat_comb_mode == "att_trans_pyramid":
                def make_hook(layer_name: str):
                    def hook(_module, _input, output):
                        self.extra_outputs[layer_name] = output
                    return hook

                net.layer1.register_forward_hook(make_hook("layer1"))
                net.layer2.register_forward_hook(make_hook("layer2"))
                net.layer3.register_forward_hook(make_hook("layer3"))
                net.layer4.register_forward_hook(make_hook("layer4"))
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
                warning("No pretrained weights loaded for ViT model")
            net.head = nn.Identity()
            return net, 1024

        if isinstance(backbone, nn.Module):
            if backbone_num_features is None:
                raise ValueError("backbone_num_features must be provided for a custom backbone.")
            return backbone, backbone_num_features

        raise ValueError(f"Unsupported backbone: {backbone}")

    def calc_head(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sh = x.shape

        if self.feat_comb_mode == "att":
            a = torch.softmax(self.attention(x), dim=1)
        elif self.feat_comb_mode == "att_trans" and self.transformer is not None:
            x = self.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
            a = torch.softmax(self.attention(x), dim=1)
        elif self.feat_comb_mode == "att_trans_pyramid" and self.transformer is not None:
            l1 = torch.mean(self.extra_outputs["layer1"], dim=(2, 3)).reshape(sh[0], sh[1], -1).permute(1, 0, 2)
            l2 = torch.mean(self.extra_outputs["layer2"], dim=(2, 3)).reshape(sh[0], sh[1], -1).permute(1, 0, 2)
            l3 = torch.mean(self.extra_outputs["layer3"], dim=(2, 3)).reshape(sh[0], sh[1], -1).permute(1, 0, 2)
            l4 = torch.mean(self.extra_outputs["layer4"], dim=(2, 3)).reshape(sh[0], sh[1], -1).permute(1, 0, 2)

            transformer_list = cast(nn.ModuleList, self.transformer)
            x = transformer_list[0](l1)
            x = transformer_list[1](torch.cat((x, l2), dim=2))
            x = transformer_list[2](torch.cat((x, l3), dim=2))
            x = transformer_list[3](torch.cat((x, l4), dim=2)).permute(1, 0, 2)
            a = torch.softmax(self.attention(x), dim=1)
        else:
            raise ValueError(f"Unsupported feature combination mode: {self.feat_comb_mode}")

        x = torch.sum(x * a, dim=1) if self.use_mil_head else x * a
        x = self.myfc(x)
        return x, a

    def forward(
        self, x: torch.Tensor, return_att: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        sh = x.shape
        x = self.net(x.reshape(sh[0] * sh[1], sh[2], sh[3], sh[4]))
        x = x.reshape(sh[0], sh[1], -1)

        if self.use_auto_att:
            x = self.auto_att(x)

        x, att = self.calc_head(x)
        if not self.use_mil_head:
            x = x.reshape(sh[0] * sh[1], -1)

        if return_att:
            return x, att
        return x
