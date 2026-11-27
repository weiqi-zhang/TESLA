from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..modules import sparse as sp
from ..modules.utils import convert_module_to_f16
from ..modules.transformer import AbsolutePositionEmbedder
from ..representations import Gaussian4D


PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]


def radical_inverse(base, n):
    val = 0
    inv_base = 1.0 / base
    inv_base_n = inv_base
    while n > 0:
        digit = n % base
        val += digit * inv_base_n
        n //= base
        inv_base_n *= inv_base
    return val


def hammersley_sequence(dim, n, num_samples):
    return [n / num_samples] + [radical_inverse(PRIMES[d], n) for d in range(dim - 1)]


class SLat4DGaussianDecoder(nn.Module):
    """
    Native 4DGS decoder: maps the structured latents of all timesteps of a sequence to 4D Gaussians.

    The latents of all timesteps share one batch element, so every shifted window of the sparse transformer
    contains the voxels of that window at all timesteps. Each active voxel of timestep k (of T) gets
    `num_gaussians` 4D Gaussians whose temporal centers are k / T plus a learned offset.

    Args:
        resolution (int): Resolution of the voxel grid.
        model_channels (int): Channels of the transformer.
        latent_channels (int): Channels of the structured latents.
        num_blocks (int): Number of transformer blocks.
        num_heads (int): Number of attention heads.
        num_head_channels (int): Channels per head, used when `num_heads` is None.
        mlp_ratio (float): Ratio of the FFN hidden size.
        window_size (int): Size of the attention windows.
        use_fp16 (bool): Whether to run the transformer blocks in FP16.
        qk_rms_norm (bool): Whether to apply RMSNorm to queries and keys.
        representation_config (dict): Parameters of the 4D Gaussian parameterization.
    """
    def __init__(
        self,
        resolution: int,
        model_channels: int,
        latent_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        window_size: int = 8,
        use_fp16: bool = False,
        qk_rms_norm: bool = False,
        representation_config: dict = None,
    ):
        super().__init__()
        self.resolution = resolution
        self.model_channels = model_channels
        self.latent_channels = latent_channels
        self.num_blocks = num_blocks
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.window_size = window_size
        self.use_fp16 = use_fp16
        self.qk_rms_norm = qk_rms_norm
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.rep_config = representation_config

        self.pos_embedder = AbsolutePositionEmbedder(model_channels)
        self.input_layer = sp.SparseLinear(latent_channels, model_channels)
        self.blocks = nn.ModuleList([
            sp.SparseTransformerBlock(
                model_channels,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                attn_mode="windowed",
                window_size=window_size,
                shift_window=window_size // 2 * (i % 2),
                qk_rms_norm=self.qk_rms_norm,
            )
            for i in range(num_blocks)
        ])

        self._calc_layout()
        self.out_layer = sp.SparseLinear(model_channels, self.out_channels)
        self._build_perturbation()

        if use_fp16:
            self.blocks.apply(convert_module_to_f16)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _build_perturbation(self) -> None:
        perturbation = [hammersley_sequence(3, i, self.rep_config['num_gaussians']) for i in range(self.rep_config['num_gaussians'])]
        perturbation = torch.tensor(perturbation).float() * 2 - 1
        perturbation = perturbation / self.rep_config['voxel_size']
        perturbation = torch.atanh(perturbation)
        self.register_buffer('offset_perturbation', perturbation)

    def _calc_layout(self) -> None:
        n = self.rep_config['num_gaussians']
        self.layout = {
            '_xyz' : {'shape': (n, 3), 'size': n * 3},
            '_t' : {'shape': (n, 1), 'size': n},
            '_features_dc' : {'shape': (n, 1, 3), 'size': n * 3},
            '_scaling' : {'shape': (n, 3), 'size': n * 3},
            '_scaling_t' : {'shape': (n, 1), 'size': n},
            '_rotation' : {'shape': (n, 4), 'size': n * 4},
            '_rotation_r' : {'shape': (n, 4), 'size': n * 4},
            '_opacity' : {'shape': (n, 1), 'size': n},
        }
        start = 0
        for k, v in self.layout.items():
            v['range'] = (start, start + v['size'])
            start += v['size']
        self.out_channels = start

    def to_representation(self, x: sp.SparseTensor, frame_layouts: List[List[slice]]) -> List[Gaussian4D]:
        """
        Convert the network outputs of a batch of sequences to 4D Gaussians.

        Args:
            x: The [N x C] sparse tensor output by the network.
            frame_layouts: For each sequence, the rows of `x` that belong to each timestep.
        """
        cfg = self.rep_config
        ret = []
        for frame_layout in frame_layouts:
            num_frames = len(frame_layout)
            params = {k: [] for k in self.layout}
            for idx, sl in enumerate(frame_layout):
                feats = x.feats[sl]
                for k, v in self.layout.items():
                    value = feats[:, v['range'][0]:v['range'][1]].reshape(-1, *v['shape']) * cfg['lr'][k]
                    if k == '_xyz':
                        if cfg['perturb_offset']:
                            value = value + self.offset_perturbation
                        value = torch.tanh(value) / self.resolution * 0.5 * cfg['voxel_size']
                        voxel_centers = (x.coords[sl][:, 1:].float() + 0.5) / self.resolution
                        value = voxel_centers.unsqueeze(1) + value
                    elif k == '_t':
                        value = torch.full(value.shape, (idx + 1) / num_frames, dtype=torch.float32, device=value.device) + value
                    params[k].append(value.flatten(0, 1))

            representation = Gaussian4D(
                aabb=[-0.5, -0.5, -0.5, 1.0, 1.0, 1.0],
                min_kernel_size=cfg['3d_filter_kernel_size'],
                t_filter_kernel_size=cfg['t_filter_kernel_size'],
                scaling_bias=cfg['scaling_bias'],
                scaling_t_bias=cfg['scaling_t_bias'],
                opacity_bias=cfg['opacity_bias'],
                tt_bias=cfg['tt_bias'],
                scaling_activation=cfg['scaling_activation'],
                device=self.device,
            )
            for k in self.layout:
                setattr(representation, k, torch.cat(params[k], dim=0))
            representation.num_frames = num_frames
            sizes = [len(p) for p in params['_xyz']]
            representation.frame_ranges = [(sum(sizes[:i]), sum(sizes[:i + 1])) for i in range(num_frames)]
            ret.append(representation)
        return ret

    def forward(self, x: sp.SparseTensor, frame_layouts: List[List[slice]]) -> List[Gaussian4D]:
        """
        Args:
            x: structured latents of B sequences; all timesteps of a sequence share its batch index.
            frame_layouts: For each sequence, the rows of `x` that belong to each timestep.
        """
        h = self.input_layer(x)
        h = h + self.pos_embedder(x.coords[:, 1:])
        h = h.type(self.dtype)
        for block in self.blocks:
            h = block(h)
        h = h.type(x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.out_layer(h)
        return self.to_representation(h, frame_layouts)
