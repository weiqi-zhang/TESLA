from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from ..modules.utils import convert_module_to_f16
from ..modules.transformer import AbsolutePositionEmbedder
from ..modules.norm import LayerNorm32
from ..modules import sparse as sp
from .temporal_ss_flow import TimestepEmbedder


class SparseResBlock3d(nn.Module):
    def __init__(
        self,
        channels: int,
        emb_channels: int,
        out_channels: Optional[int] = None,
        downsample: bool = False,
        upsample: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.out_channels = out_channels or channels
        self.downsample = downsample
        self.upsample = upsample

        assert not (downsample and upsample), "Cannot downsample and upsample at the same time"

        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = sp.SparseConv3d(channels, self.out_channels, 3)
        self.conv2 = sp.SparseConv3d(self.out_channels, self.out_channels, 3)
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, 2 * self.out_channels, bias=True),
        )
        self.skip_connection = sp.SparseLinear(channels, self.out_channels) if channels != self.out_channels else nn.Identity()
        self.updown = None
        if self.downsample:
            self.updown = sp.SparseDownsample(2)
        elif self.upsample:
            self.updown = sp.SparseUpsample(2)

    def forward(self, x: sp.SparseTensor, emb: torch.Tensor) -> sp.SparseTensor:
        emb_out = self.emb_layers(emb).type(x.dtype)
        scale, shift = torch.chunk(emb_out, 2, dim=1)

        if self.updown is not None:
            x = self.updown(x)
        h = x.replace(self.norm1(x.feats))
        h = h.replace(F.silu(h.feats))
        h = self.conv1(h)
        h = h.replace(self.norm2(h.feats)) * (1 + scale) + shift
        h = h.replace(F.silu(h.feats))
        h = self.conv2(h)
        h = h + self.skip_connection(x)

        return h


def regroup(x: sp.SparseTensor, layout: List[slice]) -> sp.SparseTensor:
    """
    Return `x` with its rows grouped into the batch elements given by `layout`.
    Features, coordinates and caches are shared with `x`.
    """
    return sp.SparseTensor(
        x.data, shape=torch.Size([len(layout), *x.shape[1:]]), layout=layout,
        scale=x._scale, spatial_cache=x._spatial_cache,
    )


class TemporalSLatFlowModel(nn.Module):
    """
    Temporal SLat DiT: a rectified-flow transformer that generates the structured latents (one feature per
    active voxel) of all timesteps of a sequence, given the voxels from the Temporal SS DiT and conditioned
    on an image and a text prompt.

    The input/output sparse convolution blocks process every timestep separately; the transformer blocks
    attend over the tokens of all timesteps of a sequence.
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
        num_io_res_blocks: int = 2,
        io_block_channels: List[int] = None,
        num_frames: int = 24,
        use_fp16: bool = False,
        use_skip_connection: bool = True,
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
        self.num_io_res_blocks = num_io_res_blocks
        self.io_block_channels = io_block_channels
        self.num_frames = num_frames
        self.use_fp16 = use_fp16
        self.use_skip_connection = use_skip_connection
        self.qk_rms_norm = qk_rms_norm
        self.dtype = torch.float16 if use_fp16 else torch.float32

        if self.io_block_channels is not None:
            assert int(np.log2(patch_size)) == np.log2(patch_size), "Patch size must be a power of 2"
            assert np.log2(patch_size) == len(io_block_channels), "Number of IO ResBlocks must match the number of stages"

        self.t_embedder = TimestepEmbedder(model_channels)
        self.pos_embedder = AbsolutePositionEmbedder(model_channels)

        self.input_layer = sp.SparseLinear(in_channels, model_channels if io_block_channels is None else io_block_channels[0])

        self.input_blocks = nn.ModuleList([])
        if io_block_channels is not None:
            for chs, next_chs in zip(io_block_channels, io_block_channels[1:] + [model_channels]):
                self.input_blocks.extend([
                    SparseResBlock3d(
                        chs,
                        model_channels,
                        out_channels=chs,
                    )
                    for _ in range(num_io_res_blocks-1)
                ])
                self.input_blocks.append(
                    SparseResBlock3d(
                        chs,
                        model_channels,
                        out_channels=next_chs,
                        downsample=True,
                    )
                )

        self.blocks = nn.ModuleList([
            sp.DualModulatedSparseTransformerCrossBlock(
                model_channels,
                text_channels,
                image_channels,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                qk_rms_norm=self.qk_rms_norm,
            )
            for _ in range(num_blocks)
        ])

        self.out_blocks = nn.ModuleList([])
        if io_block_channels is not None:
            for chs, prev_chs in zip(reversed(io_block_channels), [model_channels] + list(reversed(io_block_channels[1:]))):
                self.out_blocks.append(
                    SparseResBlock3d(
                        prev_chs * 2 if self.use_skip_connection else prev_chs,
                        model_channels,
                        out_channels=chs,
                        upsample=True,
                    )
                )
                self.out_blocks.extend([
                    SparseResBlock3d(
                        chs * 2 if self.use_skip_connection else chs,
                        model_channels,
                        out_channels=chs,
                    )
                    for _ in range(num_io_res_blocks-1)
                ])

        self.out_layer = sp.SparseLinear(model_channels if io_block_channels is None else io_block_channels[0], out_channels)

        if use_fp16:
            self.input_blocks.apply(convert_module_to_f16)
            self.blocks.apply(convert_module_to_f16)
            self.out_blocks.apply(convert_module_to_f16)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(
        self,
        x: sp.SparseTensor,
        t: torch.Tensor,
        text_cond: torch.Tensor,
        image_cond: torch.Tensor,
        frame_layout: List[slice],
    ) -> sp.SparseTensor:
        """
        Args:
            x: noisy latents of the voxels of all timesteps of B sequences, ordered by sequence, then timestep.
            t: [B] flow timesteps.
            text_cond: [B, L, C] text tokens.
            image_cond: [B, L, C] image tokens.
            frame_layout: the rows of `x` that belong to each timestep (B * num_frames slices).

        Returns:
            The predicted velocity, with the same voxels as `x`.
        """
        num_seqs = len(frame_layout) // self.num_frames
        assert len(frame_layout) == num_seqs * self.num_frames, \
            f"Expected a multiple of {self.num_frames} timesteps, got {len(frame_layout)}"

        # One batch element per timestep for the per-frame convolution blocks.
        coords = torch.cat([
            torch.cat([torch.full_like(x.coords[sl][:, :1], i), x.coords[sl][:, 1:]], dim=1)
            for i, sl in enumerate(frame_layout)
        ])
        feats = torch.cat([x.feats[sl] for sl in frame_layout]).float()
        # The shape is given so that a timestep without voxels still has its (empty) batch element.
        h = sp.SparseTensor(coords=coords, feats=feats, shape=torch.Size([len(frame_layout), feats.shape[1]]))
        h = self.input_layer(h).type(self.dtype)

        t_emb_frames = self.t_embedder(t.repeat_interleave(self.num_frames)).type(self.dtype)
        t_emb = self.t_embedder(t).type(self.dtype)
        text_cond = text_cond.type(self.dtype)
        image_cond = image_cond.type(self.dtype)

        skips = []
        for block in self.input_blocks:
            h = block(h, t_emb_frames)
            skips.append(h.feats)

        # The tokens of all timesteps of a sequence form one attention sequence.
        low_res_frame_layout = h.layout
        h = regroup(h, [
            slice(low_res_frame_layout[i * self.num_frames].start, low_res_frame_layout[(i + 1) * self.num_frames - 1].stop)
            for i in range(num_seqs)
        ])
        h = h + self.pos_embedder(h.coords[:, 1:]).type(self.dtype)
        for block in self.blocks:
            h = block(h, t_emb, text_cond, image_cond)
        h = regroup(h, low_res_frame_layout)

        for block, skip in zip(self.out_blocks, reversed(skips)):
            if self.use_skip_connection:
                h = block(h.replace(torch.cat([h.feats, skip], dim=1)), t_emb_frames)
            else:
                h = block(h, t_emb_frames)

        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.out_layer(h.type(x.dtype))
        return x.replace(h.feats)
