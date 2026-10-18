<p align="center">
<h1 align="center">TESLA: Native 4D Gaussian Splatting Generation with Temporally Structured Latents <br>
(NeurIPS 2026)</h1>
<p align="center">
    <a href="https://weiqi-zhang.github.io/"><strong>Weiqi Zhang</strong></a><sup>1*</sup>
    &middot;
    <a href="https://junshengzhou.github.io/"><strong>Junsheng Zhou</strong></a><sup>1*&dagger;</sup>
    &middot;
    <a href="https://github.com/HellexF"><strong>Juntong Fang</strong></a><sup>1*</sup>
    &middot;
    <strong>Kanle Shi</strong><sup>2</sup>
    &middot;
    <strong>Shenkun Xu</strong><sup>2</sup>
    &middot;
    <a href="https://yushen-liu.github.io/"><strong>Yu-Shen Liu</strong></a><sup>1&dagger;</sup>
</p>
<p align="center"><strong>(* Equal Contribution &dagger; Corresponding Authors)</strong></p>
<p align="center">
    <sup>1</sup>School of Software, Tsinghua University &nbsp;&nbsp;
    <sup>2</sup>Kuaishou Technology
</p>
<h3 align="center"><a href="https://weiqi-zhang.github.io/TESLA">Project Page</a> | Paper (coming soon)</h3>
<div align="center"></div>
</p>
<p align="center">
    <img src="figs/teaser.jpg" width="780" />
</p>

From one reference image and a sentence that describes the motion, TESLA generates an animated object directly as native 4D Gaussian Splatting (4DGS), without reconstructing it from generated videos or optimizing it per scene. The result can be rendered from any viewpoint at any timestep.

## News

- **[2026.10]** TESLA is accepted to NeurIPS 2026.
- **[2026.10]** The [project page](https://weiqi-zhang.github.io/TESLA) is online.
- The code is being cleaned up and will be released soon.

## Overview

<p align="center">
    <img src="figs/method.jpg" width="900" />
</p>

TESLA represents an animated object as a sequence of structured latents, one for each timestep: the active voxels of a 64&times;64&times;64 grid describe the coarse geometry, and a latent feature attached to each active voxel describes the local appearance. Generation follows the same split. Conditioned on the reference image and the prompt, the Temporal SS DiT first generates the sparse voxel structure of every timestep, and the Temporal Slat DiT then generates the appearance latents on this structure. A native 4DGS decoder with temporal self-attention maps the latent sequence directly to 4D Gaussians, so the output can be rendered at any continuous timestep rather than only at discrete video frames.

## Generation Results

### Front Views

Rendered from a fixed camera in front of the object.

<p align="center">
    <img src="figs/front_views.gif" width="780" />
</p>

### Free Viewpoints

Rendered while the camera moves around the object.

<p align="center">
    <img src="figs/free_viewpoints.gif" width="780" />
</p>

### From a Reference Image and a Prompt

<table align="center">
  <tr>
    <th>Reference image</th>
    <th>Prompt</th>
    <th>Generated 4DGS</th>
  </tr>
  <tr>
    <td align="center"><img src="figs/examples/flower-demo_input.png" width="150" /></td>
    <td align="center"><em>The flower bud slowly blooms into a flower.</em></td>
    <td align="center"><img src="figs/examples/flower-demo.gif" height="200" /></td>
  </tr>
  <tr>
    <td align="center"><img src="figs/examples/vampire_input.png" width="150" /></td>
    <td align="center"><em>The vampire flower made a bite downward.</em></td>
    <td align="center"><img src="figs/examples/vampire.gif" height="200" /></td>
  </tr>
  <tr>
    <td align="center"><img src="figs/examples/cowboy_input.png" width="150" /></td>
    <td align="center"><em>The man preparing to punch took a step forward.</em></td>
    <td align="center"><img src="figs/examples/cowboy.gif" height="200" /></td>
  </tr>
  <tr>
    <td align="center"><img src="figs/examples/fan_input.png" width="150" /></td>
    <td align="center"><em>The fan starts to spin.</em></td>
    <td align="center"><img src="figs/examples/fan.gif" height="200" /></td>
  </tr>
</table>

More results are on the [project page](https://weiqi-zhang.github.io/TESLA).

## Code

The code is being cleaned up and will be released in this repository soon. Star or watch the repository to get notified when it is available.

## Citation

If you find our work useful, please consider citing:

```bibtex
@inproceedings{zhang2026tesla,
  title={{TESLA}: Native {4D} Gaussian Splatting Generation with Temporally Structured Latents},
  author={Zhang, Weiqi and Zhou, Junsheng and Fang, Juntong and Shi, Kanle and Xu, Shenkun and Liu, Yu-Shen},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```

## Acknowledgements

TESLA builds on [TRELLIS](https://github.com/microsoft/TRELLIS) and [4D Gaussian Splatting](https://github.com/fudan-zvg/4d-gaussian-splatting). We thank their authors for releasing their code.
