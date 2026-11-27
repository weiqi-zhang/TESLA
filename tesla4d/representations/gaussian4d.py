import os
import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData, PlyElement


def inverse_sigmoid(x):
    return torch.log(x/(1-x))


class Gaussian4D:
    """
    A set of 4D Gaussians over (x, y, z, t), as in 4D Gaussian Splatting (Yang et al., ICLR 2024).

    Each primitive has a 4D mean (xyz + temporal center t), three spatial scales and a temporal scale,
    a 4D rotation given by a pair of quaternions (left and right isoclinic rotations), an opacity and a color.
    At time t, a primitive is the t-conditioned 3D Gaussian weighted by its 1D marginal over time.

    The raw parameters (`_xyz`, `_t`, ...) are set by the decoder; the `get_*` properties apply the
    activations and biases.
    """
    def __init__(
        self,
        aabb: list,
        min_kernel_size: float = 9e-4,
        t_filter_kernel_size: float = 0.018,
        scaling_bias: float = 4e-3,
        scaling_t_bias: float = 0.079,
        opacity_bias: float = 0.1,
        tt_bias: float = 0.0,
        scaling_activation: str = "softplus",
        device: str = 'cuda',
    ):
        self.device = device
        self.aabb = torch.tensor(aabb, dtype=torch.float32, device=device)
        self.min_kernel_size = min_kernel_size
        self.t_filter_kernel_size = t_filter_kernel_size
        self.tt_bias = tt_bias
        self.time_duration = [0.0, 1.0]

        if scaling_activation == "exp":
            self.scaling_activation = torch.exp
            self.scaling_inverse_activation = torch.log
        elif scaling_activation == "softplus":
            self.scaling_activation = F.softplus
            self.scaling_inverse_activation = lambda x: x + torch.log(-torch.expm1(-x))
        else:
            raise ValueError(f"Unknown scaling activation: {scaling_activation}")

        self.scale_bias = self.scaling_inverse_activation(torch.tensor(scaling_bias)).to(device)
        self.scale_t_bias = self.scaling_inverse_activation(torch.tensor(scaling_t_bias)).to(device)
        self.rots_bias = torch.zeros((4), device=device)
        self.rots_bias[0] = 1
        self.opacity_bias = inverse_sigmoid(torch.tensor(opacity_bias)).to(device)

        self._xyz = None
        self._t = None
        self._features_dc = None
        self._scaling = None
        self._scaling_t = None
        self._rotation = None
        self._rotation_r = None
        self._opacity = None

        # Set by the decoder: number of timesteps and the slice of primitives decoded from each timestep.
        self.num_frames = None
        self.frame_ranges = None

    @property
    def num_gaussians(self) -> int:
        return self._xyz.shape[0]

    @property
    def get_xyz(self):
        return self._xyz * self.aabb[None, 3:] + self.aabb[None, :3]

    @property
    def get_t(self):
        return self._t + self.tt_bias

    @property
    def get_scaling(self):
        scales = self.scaling_activation(self._scaling + self.scale_bias)
        scales = torch.square(scales) + self.min_kernel_size ** 2
        scales = torch.sqrt(scales)
        return scales

    @property
    def get_scaling_t(self):
        scales_t = self.scaling_activation(self._scaling_t + self.scale_t_bias)
        scales_t = torch.square(scales_t) + self.t_filter_kernel_size ** 2
        scales_t = torch.sqrt(scales_t)
        return scales_t

    @property
    def get_rotation(self):
        return F.normalize(self._rotation + self.rots_bias[None, :])

    @property
    def get_rotation_r(self):
        return F.normalize(self._rotation_r + self.rots_bias[None, :])

    @property
    def get_features(self):
        return self._features_dc

    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity + self.opacity_bias)

    @torch.no_grad()
    def save_ply(self, path: str):
        """
        Save the 4D Gaussians to a PLY file with the attributes of a 3D Gaussian Splatting PLY (x y z, nx ny nz,
        f_dc_*, opacity before the sigmoid, log scales scale_*, normalized rotation rot_*), plus the temporal center
        `t` (time in [0, 1]), the log temporal scale `scale_t` and the second rotation quaternion `rot_r_*`.
        """
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        xyz = self.get_xyz.cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.transpose(1, 2).flatten(start_dim=1).cpu().numpy()
        opacity = inverse_sigmoid(self.get_opacity).cpu().numpy()
        scaling = torch.log(self.get_scaling).cpu().numpy()
        rotation = self.get_rotation.cpu().numpy()
        t = self.get_t.cpu().numpy()
        scaling_t = torch.log(self.get_scaling_t).cpu().numpy()
        rotation_r = self.get_rotation_r.cpu().numpy()

        attributes = np.concatenate([xyz, normals, f_dc, opacity, scaling, rotation, t, scaling_t, rotation_r], axis=1)
        attr_names = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        attr_names += [f'f_dc_{i}' for i in range(f_dc.shape[1])]
        attr_names += ['opacity']
        attr_names += [f'scale_{i}' for i in range(scaling.shape[1])]
        attr_names += [f'rot_{i}' for i in range(rotation.shape[1])]
        attr_names += ['t', 'scale_t']
        attr_names += [f'rot_r_{i}' for i in range(rotation_r.shape[1])]

        elements = np.empty(xyz.shape[0], dtype=[(name, 'f4') for name in attr_names])
        for i, name in enumerate(attr_names):
            elements[name] = attributes[:, i]
        comments = [f'num_frames = {self.num_frames}'] if self.num_frames is not None else []
        PlyData([PlyElement.describe(elements, 'vertex')], comments=comments).write(path)
