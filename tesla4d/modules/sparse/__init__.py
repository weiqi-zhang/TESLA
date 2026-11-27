"""Sparse tensors and sparse layers (adapted from TRELLIS, MIT License).

Backends can be selected with environment variables before importing ``tesla4d``:

- ``SPARSE_BACKEND``: ``spconv`` (default) or ``torchsparse``
- ``SPARSE_ATTN_BACKEND`` (falls back to ``ATTN_BACKEND``): ``flash_attn`` (default) or ``xformers``
"""
import importlib.util
import os
from typing import *

BACKEND = 'spconv'
DEBUG = False
ATTN = 'flash_attn'


def __from_env():
    global BACKEND
    global DEBUG
    global ATTN

    env_sparse_backend = os.environ.get('SPARSE_BACKEND') or None
    env_sparse_debug = os.environ.get('SPARSE_DEBUG') or None
    env_sparse_attn = os.environ.get('SPARSE_ATTN_BACKEND') or os.environ.get('ATTN_BACKEND') or None

    if env_sparse_backend is not None:
        if env_sparse_backend not in ('spconv', 'torchsparse'):
            raise ValueError(f"SPARSE_BACKEND must be 'spconv' or 'torchsparse', got '{env_sparse_backend}'")
        BACKEND = env_sparse_backend
    if env_sparse_debug is not None:
        DEBUG = env_sparse_debug == '1'
    if env_sparse_attn is not None:
        if env_sparse_attn not in ('flash_attn', 'xformers'):
            raise ValueError(f"SPARSE_ATTN_BACKEND / ATTN_BACKEND must be 'flash_attn' or 'xformers', got '{env_sparse_attn}'")
        ATTN = env_sparse_attn


__from_env()

if importlib.util.find_spec(BACKEND) is None:
    raise ImportError(f"The sparse convolution backend '{BACKEND}' is not installed "
                      "(for spconv, install the build for your CUDA version, e.g. spconv-cu126).")
if importlib.util.find_spec(ATTN) is None:
    raise ImportError(f"The attention backend '{ATTN}' is not installed: install flash-attn, "
                      "or install xformers and set ATTN_BACKEND=xformers.")


from .basic import *
from .norm import *
from .nonlinearity import *
from .linear import *
from .attention import *
from .conv import *
from .spatial import *
from .transformer import *
