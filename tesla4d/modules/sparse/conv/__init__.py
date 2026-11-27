import os

from .. import BACKEND

__all__ = ['SparseConv3d', 'SparseInverseConv3d']

# spconv algorithm: 'native' (default, used for all results in the paper), 'implicit_gemm' or 'auto'
SPCONV_ALGO = 'native'

env_spconv_algo = os.environ.get('SPCONV_ALGO')
if env_spconv_algo is not None and env_spconv_algo in ['auto', 'implicit_gemm', 'native']:
    SPCONV_ALGO = env_spconv_algo

if BACKEND == 'torchsparse':
    from .conv_torchsparse import *
elif BACKEND == 'spconv':
    from .conv_spconv import *
