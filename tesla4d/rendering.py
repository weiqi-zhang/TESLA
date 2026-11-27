from typing import *
import numpy as np
import torch
from tqdm import tqdm
from .renderer import GaussianRenderer4D
from .representations import Gaussian4D


def extrinsics_look_at(eye: torch.Tensor, look_at: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """
    OpenCV extrinsics of cameras at `eye` looking at `look_at` ([N, 3] inputs, [N, 4, 4] output).
    From utils3d (https://github.com/EasternJournalist/utils3d, MIT License).
    """
    N = eye.shape[0]
    z = look_at - eye
    x = torch.cross(-up, z, dim=-1)
    y = torch.cross(z, x, dim=-1)
    x = x / x.norm(dim=-1, keepdim=True)
    y = y / y.norm(dim=-1, keepdim=True)
    z = z / z.norm(dim=-1, keepdim=True)
    R = torch.stack([x, y, z], dim=-2)
    t = -torch.matmul(R, eye[..., None])
    ret = torch.zeros((N, 4, 4), dtype=eye.dtype, device=eye.device)
    ret[:, :3, :3] = R
    ret[:, :3, 3] = t[:, :, 0]
    ret[:, 3, 3] = 1.
    return ret


def intrinsics_from_fov(fov: torch.Tensor) -> torch.Tensor:
    """
    OpenCV intrinsics (normalized by the image size) of a square image with field of view `fov` (radians).
    """
    focal = 0.5 / torch.tan(fov / 2)
    zero, one, half = torch.zeros_like(focal), torch.ones_like(focal), torch.full_like(focal, 0.5)
    return torch.stack([focal, zero, half, zero, focal, half, zero, zero, one]).reshape(3, 3)


def yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitchs, rs, fovs, device='cuda'):
    """
    Cameras on a sphere around the origin, z axis up. yaw = 0 is on the +y axis and yaw = pi on the -y axis.

    Args:
        yaws, pitchs (float or list): angles in radians.
        rs (float or list): distances to the origin.
        fovs (float or list): fields of view in degrees.
        device: device of the returned matrices.
    """
    is_list = isinstance(yaws, list)
    if not is_list:
        yaws = [yaws]
        pitchs = [pitchs]
    if not isinstance(rs, list):
        rs = [rs] * len(yaws)
    if not isinstance(fovs, list):
        fovs = [fovs] * len(yaws)
    extrinsics = []
    intrinsics = []
    for yaw, pitch, r, fov in zip(yaws, pitchs, rs, fovs):
        fov = torch.deg2rad(torch.tensor(float(fov))).to(device)
        yaw = torch.tensor(float(yaw)).to(device)
        pitch = torch.tensor(float(pitch)).to(device)
        orig = torch.tensor([
            torch.sin(yaw) * torch.cos(pitch),
            torch.cos(yaw) * torch.cos(pitch),
            torch.sin(pitch),
        ]).to(device) * r
        extr = extrinsics_look_at(orig[None], torch.tensor([[0, 0, 0]]).float().to(device), torch.tensor([[0, 0, 1]]).float().to(device))[0]
        intr = intrinsics_from_fov(fov)
        extrinsics.append(extr)
        intrinsics.append(intr)
    if not is_list:
        extrinsics = extrinsics[0]
        intrinsics = intrinsics[0]
    return extrinsics, intrinsics


def render_frames(
    gaussians: Gaussian4D,
    extrinsics: List[torch.Tensor],
    intrinsics: List[torch.Tensor],
    timestamps: Sequence[float],
    resolution: int = 512,
    bg_color: Tuple[float, float, float] = (1, 1, 1),
    verbose: bool = True,
) -> List[np.ndarray]:
    """
    Render one image per (camera, timestamp) pair. Returns uint8 RGB images of shape (H, W, 3).
    """
    renderer = GaussianRenderer4D(resolution=resolution, bg_color=bg_color)
    device = gaussians.get_xyz.device
    frames = []
    with torch.cuda.device(device):
        for extr, intr, timestamp in tqdm(list(zip(extrinsics, intrinsics, timestamps)), desc='Rendering', disable=not verbose):
            color = renderer.render(gaussians, extr.to(device), intr.to(device), timestamp)['color']
            frames.append(np.clip(color.cpu().numpy().transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8))
    return frames


def render_orbit_video(
    gaussians: Gaussian4D,
    num_cycles: int = 4,
    frames_per_cycle: Optional[int] = None,
    resolution: int = 512,
    bg_color: Tuple[float, float, float] = (1, 1, 1),
    r: float = 2,
    fov: float = 40,
    verbose: bool = True,
) -> List[np.ndarray]:
    """
    The camera circles the object once while the motion is played `num_cycles` times;
    each cycle covers 1 / num_cycles of the circle. The camera pitch is 0.25 + 0.5 * sin(yaw).
    """
    frames_per_cycle = frames_per_cycle or gaussians.num_frames
    yaws = torch.cat([
        torch.linspace(2 * 3.1415 * i / num_cycles, 2 * 3.1415 * (i + 1) / num_cycles, frames_per_cycle)
        for i in range(num_cycles)
    ])
    pitchs = 0.25 + 0.5 * torch.sin(yaws)
    timestamps = np.concatenate([np.linspace(1 / frames_per_cycle, 1, frames_per_cycle)] * num_cycles)
    extrinsics, intrinsics = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws.tolist(), pitchs.tolist(), r, fov, device=gaussians.get_xyz.device)
    return render_frames(gaussians, extrinsics, intrinsics, timestamps, resolution, bg_color, verbose)


def render_fixed_view_video(
    gaussians: Gaussian4D,
    yaw: float = np.pi,
    pitch: float = 0.0,
    num_frames: Optional[int] = None,
    resolution: int = 512,
    bg_color: Tuple[float, float, float] = (1, 1, 1),
    r: float = 2,
    fov: float = 40,
    verbose: bool = True,
) -> List[np.ndarray]:
    """
    One playback of the motion from a fixed camera. The default yaw = pi looks at the front of the object (-y side).
    `num_frames` (default: the number of generated timesteps) can be larger to render in-between timesteps.
    """
    num_frames = num_frames or gaussians.num_frames
    extrinsics, intrinsics = yaw_pitch_r_fov_to_extrinsics_intrinsics([float(yaw)] * num_frames, [float(pitch)] * num_frames, r, fov,
                                                                      device=gaussians.get_xyz.device)
    timestamps = np.linspace(1 / num_frames, 1, num_frames)
    return render_frames(gaussians, extrinsics, intrinsics, timestamps, resolution, bg_color, verbose)
