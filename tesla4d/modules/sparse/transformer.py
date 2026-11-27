from typing import *
import torch
import torch.nn as nn
from .basic import SparseTensor
from .linear import SparseLinear
from .nonlinearity import SparseGELU
from .attention import SparseMultiHeadAttention
from ..norm import LayerNorm32


__all__ = [
    'SparseFeedForwardNet',
    'SparseTransformerBlock',
    'DualModulatedSparseTransformerCrossBlock',
]


class SparseFeedForwardNet(nn.Module):
    def __init__(self, channels: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.mlp = nn.Sequential(
            SparseLinear(channels, int(channels * mlp_ratio)),
            SparseGELU(approximate="tanh"),
            SparseLinear(int(channels * mlp_ratio), channels),
        )

    def forward(self, x: SparseTensor) -> SparseTensor:
        return self.mlp(x)


class SparseTransformerBlock(nn.Module):
    """
    Sparse Transformer block (MSA + FFN).
    """
    def __init__(
        self,
        channels: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_mode: Literal["full", "windowed"] = "full",
        window_size: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        qk_rms_norm: bool = False,
        qkv_bias: bool = True,
        ln_affine: bool = False,
    ):
        super().__init__()
        self.norm1 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.attn = SparseMultiHeadAttention(
            channels,
            num_heads=num_heads,
            attn_mode=attn_mode,
            window_size=window_size,
            shift_window=shift_window,
            qkv_bias=qkv_bias,
            qk_rms_norm=qk_rms_norm,
        )
        self.mlp = SparseFeedForwardNet(
            channels,
            mlp_ratio=mlp_ratio,
        )

    def forward(self, x: SparseTensor) -> SparseTensor:
        h = x.replace(self.norm1(x.feats))
        h = self.attn(h)
        x = x + h
        h = x.replace(self.norm2(x.feats))
        h = self.mlp(h)
        x = x + h
        return x


class DualModulatedSparseTransformerCrossBlock(nn.Module):
    """
    Block of the Temporal SLat DiT: self-attention over the tokens of all timesteps, text and image
    cross-attention in parallel (their outputs are added), and an FFN, with adaLN timestep modulation.
    """
    def __init__(
        self,
        channels: int,
        text_channels: int,
        image_channels: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qk_rms_norm: bool = False,
        qkv_bias: bool = True,
    ):
        super().__init__()
        self.norm1 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm3 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.self_attn = SparseMultiHeadAttention(
            channels,
            num_heads=num_heads,
            type="self",
            attn_mode="full",
            qkv_bias=qkv_bias,
            qk_rms_norm=qk_rms_norm,
        )
        self.text_cross_attn = SparseMultiHeadAttention(
            channels,
            ctx_channels=text_channels,
            num_heads=num_heads,
            type="cross",
            qkv_bias=qkv_bias,
        )
        self.image_cross_attn = SparseMultiHeadAttention(
            channels,
            ctx_channels=image_channels,
            num_heads=num_heads,
            type="cross",
            qkv_bias=qkv_bias,
        )
        self.mlp = SparseFeedForwardNet(
            channels,
            mlp_ratio=mlp_ratio,
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(channels, 6 * channels, bias=True)
        )

    def forward(self, x: SparseTensor, mod: torch.Tensor, text_cond: torch.Tensor, image_cond: torch.Tensor) -> SparseTensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(mod).chunk(6, dim=1)
        h = x.replace(self.norm1(x.feats))
        h = h * (1 + scale_msa) + shift_msa
        h = self.self_attn(h)
        h = h * gate_msa
        x = x + h
        h = x.replace(self.norm2(x.feats))
        h_text = self.text_cross_attn(h, text_cond)
        h_image = self.image_cross_attn(h, image_cond)
        # The released weights were trained with the normalized features as the residual here.
        x = h + h_text + h_image
        h = x.replace(self.norm3(x.feats))
        h = h * (1 + scale_mlp) + shift_mlp
        h = self.mlp(h)
        h = h * gate_mlp
        x = x + h
        return x
