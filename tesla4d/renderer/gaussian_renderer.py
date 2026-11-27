#
# Adapted from the Gaussian renderers of 3D Gaussian Splatting, 4D Gaussian Splatting and TRELLIS.
#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file (submodules/diff-gaussian-rasterization-4d/LICENSE.md).
#
# For inquiries contact  george.drettakis@inria.fr
#
import math
import torch
from ..representations import Gaussian4D


def intrinsics_to_projection(
        intrinsics: torch.Tensor,
        near: float,
        far: float,
    ) -> torch.Tensor:
    """
    OpenCV intrinsics to OpenGL perspective matrix

    Args:
        intrinsics (torch.Tensor): [3, 3] OpenCV intrinsics matrix
        near (float): near plane to clip
        far (float): far plane to clip
    Returns:
        (torch.Tensor): [4, 4] OpenGL perspective matrix
    """
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    ret = torch.zeros((4, 4), dtype=intrinsics.dtype, device=intrinsics.device)
    ret[0, 0] = 2 * fx
    ret[1, 1] = 2 * fy
    ret[0, 2] = 2 * cx - 1
    ret[1, 2] = - 2 * cy + 1
    ret[2, 2] = far / (far - near)
    ret[2, 3] = near * far / (near - far)
    ret[3, 2] = 1.
    return ret


class GaussianRenderer4D:
    """
    Renders 4D Gaussians at a given timestep with the 4DGS CUDA rasterizer
    (`submodules/diff-gaussian-rasterization-4d`).

    Args:
        resolution (int): Width and height of the rendered images.
        near (float), far (float): Clipping planes.
        bg_color (tuple): Background color in [0, 1].
    """
    def __init__(self, resolution: int = 512, near: float = 0.8, far: float = 1.6, bg_color=(1, 1, 1)):
        from diff_gaussian_rasterization_4d import _C
        self._C = _C
        self.resolution = resolution
        self.near = near
        self.far = far
        self.bg_color = bg_color

    @torch.no_grad()
    def render(
        self,
        gaussians: Gaussian4D,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
        timestamp: float,
    ) -> dict:
        """
        Args:
            gaussians: the 4D Gaussians.
            extrinsics: (4, 4) OpenCV world-to-camera matrix.
            intrinsics: (3, 3) OpenCV intrinsics, normalized by the image size.
            timestamp: time in [0, 1]; timestep k of T is at k / T.

        Returns:
            dict with `color` (3, H, W), `depth` and `alpha` (1, H, W).
        """
        bg = torch.tensor(self.bg_color, dtype=torch.float32, device=gaussians.get_xyz.device)
        view = extrinsics
        perspective = intrinsics_to_projection(intrinsics, self.near, self.far)
        camera_center = torch.inverse(view)[:3, 3]
        fovx = 2 * torch.atan(0.5 / intrinsics[0, 0])
        fovy = 2 * torch.atan(0.5 / intrinsics[1, 1])

        means3D = gaussians.get_xyz
        empty = torch.Tensor([])
        num_rendered, color, flow, depth, T, radii, *_ = self._C.rasterize_gaussians(
            bg,
            means3D,
            empty,                                  # precomputed colors (unused, colors come from the SH coefficients)
            torch.zeros_like(means3D[:, :2]),       # 2D flow
            gaussians.get_opacity,
            gaussians.get_t,
            gaussians.get_scaling,
            gaussians.get_scaling_t,
            gaussians.get_rotation,
            gaussians.get_rotation_r,
            1.0,                                    # scale modifier
            empty,                                  # precomputed 3D covariances (unused)
            view.T.contiguous(),
            (perspective @ view).T.contiguous(),
            math.tan(fovx * 0.5),
            math.tan(fovy * 0.5),
            self.resolution,
            self.resolution,
            gaussians.get_features,
            0,                                      # SH degree
            0,                                      # temporal SH degree
            camera_center,
            float(timestamp),
            gaussians.time_duration[1] - gaussians.time_duration[0],
            True,                                   # 4D rotation
            4,                                      # Gaussian dimension
            False,                                  # force 3D SH
            False,                                  # prefiltered
            False,                                  # debug
        )
        return {'color': color, 'depth': depth, 'alpha': 1 - T}
