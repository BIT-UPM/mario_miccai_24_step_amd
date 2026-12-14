"""Shared self-attention, cross-attention, and bidirectional cross-attention modules."""

from __future__ import annotations

import torch
import torch.nn as nn
from timm.layers import DropPath, Mlp


class BiCrossAttention(nn.Module):
    """Bidirectional cross-attention between B-scan feature sequences from two consecutive visits."""

    def __init__(self, d_in: int, d_out_kq: int, d_out_v: int) -> None:
        super().__init__()
        self.d_out_kq = d_out_kq
        self.W_query_1 = nn.Parameter(torch.empty(d_in, d_out_kq))
        self.W_key_1 = nn.Parameter(torch.empty(d_in, d_out_kq))
        self.W_value_1 = nn.Parameter(torch.empty(d_in, d_out_v))

        self.W_query_2 = nn.Parameter(torch.empty(d_in, d_out_kq))
        self.W_key_2 = nn.Parameter(torch.empty(d_in, d_out_kq))
        self.W_value_2 = nn.Parameter(torch.empty(d_in, d_out_v))

        for param in self.parameters():
            nn.init.xavier_uniform_(param)

    def forward_ca(
        self,
        x_1: torch.Tensor,
        x_2: torch.Tensor,
        w_query: torch.Tensor,
        w_key: torch.Tensor,
        w_value: torch.Tensor,
    ) -> torch.Tensor:
        queries_1 = x_1 @ w_query
        keys_2 = x_2 @ w_key
        values_2 = x_2 @ w_value

        attn_scores = queries_1 @ torch.transpose(keys_2, 1, 2)
        attn_weights = torch.softmax(attn_scores / (self.d_out_kq**0.5), dim=-1)
        return attn_weights @ values_2

    def forward(self, x_1: torch.Tensor, x_2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        context_vec_2 = self.forward_ca(x_1, x_2, self.W_query_1, self.W_key_2, self.W_value_2)
        context_vec_1 = self.forward_ca(x_2, x_1, self.W_query_2, self.W_key_1, self.W_value_1)
        return context_vec_1, context_vec_2


class BiCrossAttentionLayer(nn.Module):
    """Pre-norm residual bidirectional cross-attention block with shared feed-forward MLP."""

    def __init__(
        self,
        d_in: int,
        d_out_kq: int,
        d_out_v: int,
        mlp_ratio: int = 2,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.cross_att = BiCrossAttention(d_in, d_out_kq, d_out_v)
        self.norm1 = nn.LayerNorm(d_in, eps=1e-6)
        self.norm2 = nn.LayerNorm(d_in, eps=1e-6)

        self.mlp = Mlp(d_in, d_in * mlp_ratio, d_in, drop=0.1)
        nn.init.xavier_uniform_(self.mlp.fc1.weight)
        nn.init.xavier_uniform_(self.mlp.fc2.weight)
        nn.init.constant_(self.mlp.fc1.bias, 0)
        nn.init.constant_(self.mlp.fc2.bias, 0)

        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x_1: torch.Tensor, x_2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c1, c2 = self.cross_att(self.norm1(x_1), self.norm1(x_2))
        x_1 = x_1 + self.drop_path1(c1)
        x_2 = x_2 + self.drop_path1(c2)
        out1 = x_1 + self.drop_path2(self.mlp(self.norm2(x_1)))
        out2 = x_2 + self.drop_path2(self.mlp(self.norm2(x_2)))
        return out1, out2


class BiCrossAttentionEncoder(nn.Module):
    """Stack of ``BiCrossAttentionLayer`` blocks with feature reduction (``mean`` or ``concat``)."""

    def __init__(
        self,
        d_in: int,
        d_out_kq: int,
        d_out_v: int,
        n_layers: int,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if reduction not in ("mean", "concat"):
            raise ValueError(f"Unsupported reduction '{reduction}'. Expected 'mean' or 'concat'.")
        self.layers = nn.ModuleList(
            [BiCrossAttentionLayer(d_in, d_out_kq, d_out_v) for _ in range(n_layers)]
        )
        self.reduction = reduction

    def forward(self, x_1: torch.Tensor, x_2: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x_1, x_2 = layer(x_1, x_2)
        if self.reduction == "mean":
            return (x_1 + x_2) / 2
        return torch.cat([x_1, x_2], dim=-1)


class AutoAttentionLayer(nn.Module):
    """Pre-norm multi-head self-attention block with feed-forward MLP."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 1,
        mlp_ratio: int = 2,
        drop_path: float = 0.1,
    ) -> None:
        super().__init__()
        self.auto_att = nn.MultiheadAttention(embed_dim, num_heads, dropout=drop_path)
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)

        self.mlp = Mlp(embed_dim, embed_dim * mlp_ratio, embed_dim, drop=0.1)
        nn.init.xavier_uniform_(self.mlp.fc1.weight)
        nn.init.xavier_uniform_(self.mlp.fc2.weight)
        nn.init.constant_(self.mlp.fc1.bias, 0)
        nn.init.constant_(self.mlp.fc2.bias, 0)

        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x)
        x = x + self.drop_path1(self.auto_att(x, x, x)[0])
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class AutoAttentionEncoder(nn.Module):
    """Stack of ``AutoAttentionLayer`` blocks."""

    def __init__(self, embed_dim: int, num_heads: int = 1, n_layers: int = 1) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [AutoAttentionLayer(embed_dim, num_heads=num_heads) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class CrossAttentionLayer(nn.Module):
    """Unidirectional multi-head cross-attention block with feed-forward MLP."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 1,
        mlp_ratio: int = 2,
        drop_path: float = 0.1,
    ) -> None:
        super().__init__()
        self.auto_att = nn.MultiheadAttention(embed_dim, num_heads, dropout=drop_path)
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)

        self.mlp = Mlp(embed_dim, embed_dim * mlp_ratio, embed_dim, drop=0.1)
        nn.init.xavier_uniform_(self.mlp.fc1.weight)
        nn.init.xavier_uniform_(self.mlp.fc2.weight)
        nn.init.constant_(self.mlp.fc1.bias, 0)
        nn.init.constant_(self.mlp.fc2.bias, 0)

        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x_0: torch.Tensor, x_1: torch.Tensor) -> torch.Tensor:
        x_0 = self.norm1(x_0)
        x_1 = self.norm1(x_1)
        x = x_0 + self.drop_path1(self.auto_att(x_0, x_1, x_1)[0])
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class CrossAttentionEncoder(nn.Module):
    """Stack of ``CrossAttentionLayer`` blocks."""

    def __init__(self, embed_dim: int, num_heads: int = 1, n_layers: int = 1) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [CrossAttentionLayer(embed_dim, num_heads=num_heads) for _ in range(n_layers)]
        )

    def forward(self, x_0: torch.Tensor, x_1: torch.Tensor) -> torch.Tensor:
        x = x_0
        for layer in self.layers:
            x = layer(x, x_1)
        return x
