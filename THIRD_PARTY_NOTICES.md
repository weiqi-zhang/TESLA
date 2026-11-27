# Third-party code

TESLA's own code is released under the MIT License (`LICENSE`). TESLA is built on
[TRELLIS](https://github.com/microsoft/TRELLIS), and parts of this repository are adapted from third-party code that
keeps its original license:

| Files | Origin | License |
|---|---|---|
| `tesla4d/modules/sparse/` | TRELLIS `trellis/modules/sparse/`. `basic.py`, `linear.py`, `nonlinearity.py`, `norm.py`, `conv/conv_spconv.py`, `conv/conv_torchsparse.py`, `attention/full_attn.py` and `attention/windowed_attn.py` are unchanged; `__init__.py` and `conv/__init__.py` import the modules directly, check that the backends are installed and default to the `native` spconv algorithm; `spatial.py` computes the downsampling codes in int64; `attention/modules.py` and `transformer.py` keep only the attention modes TESLA uses and add the dual-condition block | MIT (TRELLIS) |
| `tesla4d/modules/` (`attention.py`, `norm.py`, `spatial.py`, `transformer.py`, `utils.py`) | TRELLIS `trellis/modules/`, with 4D patchify/unpatchify and the dual-condition block added | MIT (TRELLIS) |
| `tesla4d/models/ss_decoder.py` | TRELLIS sparse structure decoder, unchanged | MIT (TRELLIS) |
| `tesla4d/models/temporal_ss_flow.py`, `temporal_slat_flow.py`, `decoder_4dgs.py` | adapted from the TRELLIS sparse structure flow, structured latent flow and Gaussian decoder | MIT (TRELLIS) |
| `tesla4d/pipeline.py`, `tesla4d/samplers.py`, `tesla4d/representations/` | adapted from the TRELLIS pipeline, flow samplers and Gaussian representation | MIT (TRELLIS) |
| `tesla4d/rendering.py` | camera utilities from TRELLIS and [utils3d](https://github.com/EasternJournalist/utils3d) (`extrinsics_look_at`, `intrinsics_from_fov_xy`) | MIT (TRELLIS, utils3d) |
| `tesla4d/renderer/gaussian_renderer.py` | adapted from the Gaussian renderers of 3D Gaussian Splatting (Inria), 4D Gaussian Splatting and TRELLIS | Gaussian-Splatting License (`submodules/diff-gaussian-rasterization-4d/LICENSE.md`) |
| `submodules/diff-gaussian-rasterization-4d/` | the CUDA rasterizer of [4D Gaussian Splatting](https://github.com/fudan-zvg/4d-gaussian-splatting), based on the rasterizer of [3D Gaussian Splatting](https://github.com/graphdeco-inria/diff-gaussian-rasterization); changes are listed in its `README.md` | Gaussian-Splatting License (`submodules/diff-gaussian-rasterization-4d/LICENSE.md`): non-commercial research and evaluation use |
| `submodules/diff-gaussian-rasterization-4d/third_party/glm/` | [GLM](https://github.com/g-truc/glm) 0.9.9.9 headers | Happy Bunny License or MIT (`copying.txt`) |

Models used at inference but not included in this repository: DINOv2 ViT-L/14 with registers (Apache-2.0, loaded
through `torch.hub`), the CLIP ViT-L/14 text encoder (loaded from Hugging Face; MIT License of the
[openai/CLIP](https://github.com/openai/CLIP) repository) and the u2net model used by rembg
([U²-Net](https://github.com/xuebinqin/U-2-Net), Apache-2.0; rembg itself is MIT).
The TESLA checkpoints (coming soon) include the sparse structure decoder of TRELLIS-image-large (MIT), unchanged, as
`ckpts/ss_dec_conv3d_16l8_fp16`.

## TRELLIS

```
MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE
```

## utils3d

```
MIT License

Copyright (c) 2022 EasternJournalist

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
