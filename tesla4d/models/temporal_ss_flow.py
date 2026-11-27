from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from ..modules.utils import convert_module_to_f16
from ..modules.transformer import AbsolutePositionEmbedder, DualModulatedTransformerCrossBlock
from ..modules.spatial import patchify4d, unpatchify4d


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.

        Args:
            t: a 1-D Tensor of N indices, one per batch element.
                These may be fractional.
            dim: the dimension of the output.
            max_period: controls the minimum frequency of the embeddings.

        Returns:
            an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -np.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class TemporalSSFlowModel(nn.Module):
    """
    Temporal SS DiT: a rectified-flow transformer that generates the sparse-structure latents of all
    timesteps of a sequence, [B, T, C, R, R, R], conditioned on an image and a text prompt.

    The latent grids are split into patches and the tokens of all timesteps attend to each other.
    Every token gets a sin-cos embedding of its (t, x, y, z) position.
    """
    def __init__(
        self,
        resolution: int,
        in_channels: int,
        model_channels: int,
        text_channels: int,
        image_channels: int,
        out_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        patch_size: int = 2,
        num_frames: int = 24,
        use_fp16: bool = False,
        qk_rms_norm: bool = False,
    ):
        super().__init__()
        self.resolution = resolution
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.text_channels = text_channels
        self.image_channels = image_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.use_fp16 = use_fp16
        self.qk_rms_norm = qk_rms_norm
        self.dtype = torch.float16 if use_fp16 else torch.float32

        self.t_embedder = TimestepEmbedder(model_channels)

        spatial_res = resolution // patch_size
        coords = torch.meshgrid(
            torch.arange(num_frames),
            torch.arange(spatial_res),
            torch.arange(spatial_res),
            torch.arange(spatial_res),
            indexing='ij'
        )
        coords = torch.stack(coords, dim=-1).reshape(-1, 4)
        self.register_buffer("pos_emb", AbsolutePositionEmbedder(model_channels, 4)(coords))

        self.input_layer = nn.Linear(in_channels * patch_size**3, model_channels)

        self.blocks = nn.ModuleList([
            DualModulatedTransformerCrossBlock(
                model_channels,
                text_channels,
                image_channels,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                qk_rms_norm=self.qk_rms_norm,
            )
            for _ in range(num_blocks)
        ])

        self.out_layer = nn.Linear(model_channels, out_channels * patch_size**3)

        if use_fp16:
            self.blocks.apply(convert_module_to_f16)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, x: torch.Tensor, t: torch.Tensor, text_cond: torch.Tensor, image_cond: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        assert [*x.shape] == [x.shape[0], self.num_frames, self.in_channels, *[self.resolution] * 3], \
                f"Input shape mismatch, got {x.shape}, expected {[x.shape[0], self.num_frames, self.in_channels, *[self.resolution] * 3]}"

        h = patchify4d(x, self.patch_size)
        h = h.view(*h.shape[:2], -1).permute(0, 2, 1).contiguous()

        h = self.input_layer(h)
        h = h + self.pos_emb[None]
        t_emb = self.t_embedder(t)
        t_emb = t_emb.type(self.dtype)
        h = h.type(self.dtype)
        text_cond = text_cond.type(self.dtype)
        image_cond = image_cond.type(self.dtype)
        for block in self.blocks:
            h = block(h, t_emb, text_cond, image_cond)
        h = h.type(x.dtype)
        h = F.layer_norm(h, h.shape[-1:])
        h = self.out_layer(h)

        h = h.permute(0, 2, 1).view(h.shape[0], h.shape[2], T, *[self.resolution // self.patch_size] * 3)
        h = unpatchify4d(h, self.patch_size).contiguous()

        return h
