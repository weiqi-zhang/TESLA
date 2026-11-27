# diff-gaussian-rasterization-4d

The CUDA rasterizer of 4D Gaussian Splatting, used by TESLA to render 4D Gaussians at a given timestep.

- Origin: `diff-gaussian-rasterization/` of [4D Gaussian Splatting](https://github.com/fudan-zvg/4d-gaussian-splatting)
  (Yang et al., ICLR 2024), from before the `prefilter_var` argument was added. It is based on the rasterizer of
  [3D Gaussian Splatting](https://github.com/graphdeco-inria/diff-gaussian-rasterization) (Inria).
- Changes: the package is renamed to `diff_gaussian_rasterization_4d` so that it can be installed next to the 3DGS
  rasterizer, `cuda_rasterizer/rasterizer_impl.h` includes `<cstdint>` (needed by GCC 13), and the debug compile
  flags (`-g -G`) are removed.
- `third_party/glm/` contains the headers of [GLM](https://github.com/g-truc/glm) 0.9.9.9
  (commit 5c46b9c07008ae65cb81ab79cd677ecc1934b903, the version used by the 3DGS rasterizer).

This code is licensed under the Gaussian-Splatting License (`LICENSE.md`): free for non-commercial, research and
evaluation use. GLM is licensed under the Happy Bunny License or the MIT License (`third_party/glm/copying.txt`).

Install (needs the CUDA toolkit matching your PyTorch build):

```bash
pip install --no-build-isolation .
```
