import torch


def pixel_shuffle_3d(x: torch.Tensor, scale_factor: int) -> torch.Tensor:
    """
    3D pixel shuffle.
    """
    B, C, H, W, D = x.shape
    C_ = C // scale_factor**3
    x = x.reshape(B, C_, scale_factor, scale_factor, scale_factor, H, W, D)
    x = x.permute(0, 1, 5, 2, 6, 3, 7, 4)
    x = x.reshape(B, C_, H*scale_factor, W*scale_factor, D*scale_factor)
    return x


def patchify4d(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """
    Patchify the spatial dimensions of a sequence of 3D grids.

    Args:
        x (torch.Tensor): (B, T, C, *spatial) tensor
        patch_size (int): Patch size

    Returns:
        (B, C * patch_size**3, T, *spatial // patch_size) tensor
    """
    DIM = x.dim() - 3
    for d in range(3, DIM + 3):
        assert x.shape[d] % patch_size == 0, f"Dimension {d} of input tensor must be divisible by patch size, got {x.shape[d]} and {patch_size}"

    x = x.reshape(*x.shape[:3], *sum([[x.shape[d] // patch_size, patch_size] for d in range(3, DIM + 3)], []))
    x = x.permute(0, 2, *([2 * i + 4 for i in range(DIM)] + [1] + [2 * i + 3 for i in range(DIM)]))
    x = x.reshape(x.shape[0], x.shape[1] * (patch_size ** DIM), *(x.shape[-DIM-1:]))
    return x


def unpatchify4d(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """
    Inverse of `patchify4d`.

    Args:
        x (torch.Tensor): (B, C * patch_size**3, T, *spatial) tensor
        patch_size (int): Patch size

    Returns:
        (B, T, C, *spatial * patch_size) tensor
    """
    DIM = x.dim() - 3
    assert x.shape[1] % (patch_size ** DIM) == 0, f"Second dimension of input tensor must be divisible by patch size to unpatchify, got {x.shape[1]} and {patch_size ** DIM}"

    T = x.shape[2]
    x = x.reshape(x.shape[0], x.shape[1] // (patch_size ** DIM), *([patch_size] * DIM), T, *(x.shape[-DIM:]))
    # (B, C, *patch, T, *spatial) -> (B, C, T, spatial_0, patch_0, spatial_1, patch_1, ...)
    perm_dims = [0, 1, 2 + DIM]
    for i in range(DIM):
        perm_dims.extend([2 + DIM + 1 + i, 2 + i])
    x = x.permute(*perm_dims)
    x = x.reshape(x.shape[0], x.shape[1], x.shape[2], *[x.shape[3 + 2 * i] * x.shape[3 + 2 * i + 1] for i in range(DIM)])
    x = x.permute(0, 2, 1, *range(3, x.dim()))
    return x
