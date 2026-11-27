"""Dense multi-head attention (adapted from TRELLIS, MIT License).

The backend is selected with the ``ATTN_BACKEND`` environment variable: ``flash_attn`` (default) or ``xformers``.
"""
import os
from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F


BACKEND = os.environ.get('ATTN_BACKEND') or 'flash_attn'
if BACKEND not in ('flash_attn', 'xformers'):
    raise ValueError(f"ATTN_BACKEND must be 'flash_attn' or 'xformers', got '{BACKEND}'")
try:
    if BACKEND == 'xformers':
        import xformers.ops as xops
    else:
        import flash_attn
except ImportError as e:
    raise ImportError(f"The attention backend '{BACKEND}' is not installed: install flash-attn, "
                      "or install xformers and set ATTN_BACKEND=xformers.") from e


__all__ = [
    'scaled_dot_product_attention',
    'MultiHeadRMSNorm',
    'MultiHeadAttention',
]


def scaled_dot_product_attention(*args) -> torch.Tensor:
    """
    Apply scaled dot product attention.

    Args (one of):
        qkv: A [N, L, 3, H, C] tensor containing Qs, Ks, and Vs.
        q, kv: A [N, L, H, C] tensor of Qs and a [N, L, 2, H, C] tensor of Ks and Vs.
        q, k, v: [N, L, H, C] tensors of Qs, Ks, and Vs.

    Returns:
        A [N, L, H, C] tensor.
    """
    assert len(args) in (1, 2, 3), f"Invalid number of arguments, got {len(args)}, expected 1, 2, or 3"
    if len(args) == 1:
        qkv = args[0]
        assert len(qkv.shape) == 5 and qkv.shape[2] == 3, f"Invalid shape for qkv, got {qkv.shape}, expected [N, L, 3, H, C]"
    elif len(args) == 2:
        q, kv = args
        assert q.shape[0] == kv.shape[0], f"Batch size mismatch, got {q.shape[0]} and {kv.shape[0]}"
        assert len(q.shape) == 4, f"Invalid shape for q, got {q.shape}, expected [N, L, H, C]"
        assert len(kv.shape) == 5, f"Invalid shape for kv, got {kv.shape}, expected [N, L, 2, H, C]"
    else:
        q, k, v = args
        assert q.shape[0] == k.shape[0] == v.shape[0], f"Batch size mismatch, got {q.shape[0]}, {k.shape[0]}, and {v.shape[0]}"

    if BACKEND == 'flash_attn':
        if len(args) == 1:
            return flash_attn.flash_attn_qkvpacked_func(qkv)
        elif len(args) == 2:
            return flash_attn.flash_attn_kvpacked_func(q, kv)
        return flash_attn.flash_attn_func(q, k, v)

    if len(args) == 1:
        q, k, v = qkv.unbind(dim=2)
    elif len(args) == 2:
        k, v = kv.unbind(dim=2)
    return xops.memory_efficient_attention(q, k, v)


class MultiHeadRMSNorm(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (F.normalize(x.float(), dim = -1) * self.gamma * self.scale).to(x.dtype)


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        ctx_channels: Optional[int] = None,
        type: Literal["self", "cross"] = "self",
        qkv_bias: bool = True,
        qk_rms_norm: bool = False,
    ):
        super().__init__()
        assert channels % num_heads == 0
        assert type in ["self", "cross"], f"Invalid attention type: {type}"
        self.channels = channels
        self.head_dim = channels // num_heads
        self.ctx_channels = ctx_channels if ctx_channels is not None else channels
        self.num_heads = num_heads
        self._type = type
        self.qk_rms_norm = qk_rms_norm

        if self._type == "self":
            self.to_qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        else:
            self.to_q = nn.Linear(channels, channels, bias=qkv_bias)
            self.to_kv = nn.Linear(self.ctx_channels, channels * 2, bias=qkv_bias)

        if self.qk_rms_norm:
            self.q_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
            self.k_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)

        self.to_out = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, C = x.shape
        if self._type == "self":
            qkv = self.to_qkv(x)
            qkv = qkv.reshape(B, L, 3, self.num_heads, -1)
            if self.qk_rms_norm:
                q, k, v = qkv.unbind(dim=2)
                q = self.q_rms_norm(q)
                k = self.k_rms_norm(k)
                h = scaled_dot_product_attention(q, k, v)
            else:
                h = scaled_dot_product_attention(qkv)
        else:
            Lkv = context.shape[1]
            q = self.to_q(x)
            kv = self.to_kv(context)
            q = q.reshape(B, L, self.num_heads, -1)
            kv = kv.reshape(B, Lkv, 2, self.num_heads, -1)
            if self.qk_rms_norm:
                q = self.q_rms_norm(q)
                k, v = kv.unbind(dim=2)
                k = self.k_rms_norm(k)
                h = scaled_dot_product_attention(q, k, v)
            else:
                h = scaled_dot_product_attention(q, kv)
        h = h.reshape(B, L, -1)
        h = self.to_out(h)
        return h
