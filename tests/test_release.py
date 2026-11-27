"""Release tests:  python -m pytest tests -q

The CPU tests run anywhere. The tests that load the weights or run the pipeline are skipped when `weights/`
(or the directory in $TESLA_WEIGHTS), a GPU, spconv or the attention backend is missing.
"""
import importlib.util
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.environ.get("TESLA_WEIGHTS", os.path.join(ROOT, "weights"))
HAS_WEIGHTS = os.path.isfile(os.path.join(WEIGHTS, "pipeline.json"))
CKPTS = {
    "ss_flow_model": ("ss_flow_4d_dit_L_16l8_fp16", 643.84e6),
    "ss_decoder": ("ss_dec_conv3d_16l8_fp16", 73.67e6),
    "slat_flow_model": ("slat_flow_4d_dit_L_64l8p2_fp16", 688.61e6),
    "slat_decoder": ("slat_dec_4dgs_swin8_B_64l8gs32_fp16", 85.52e6),
}
_ATTN = os.environ.get("ATTN_BACKEND", "flash_attn")
BACKENDS = all(importlib.util.find_spec(m) is not None for m in
               {_ATTN, os.environ.get("SPARSE_ATTN_BACKEND") or _ATTN, os.environ.get("SPARSE_BACKEND", "spconv")})
needs_backends = pytest.mark.skipif(
    not BACKENDS, reason="spconv or the attention backend is not installed (set ATTN_BACKEND=xformers to use xformers)")
PROMPT = "The dinosaur ran forward with its steps."


def test_patchify4d_roundtrip():
    from tesla4d.modules.spatial import patchify4d, unpatchify4d

    x = torch.randn(2, 24, 8, 16, 16, 16)
    h = patchify4d(x, 2)
    assert h.shape == (2, 8 * 2 ** 3, 24, 8, 8, 8)
    assert torch.equal(unpatchify4d(h, 2), x)


def test_cli(tmp_path):
    from tesla4d.cli import build_parser, collect_samples

    args = build_parser().parse_args(["--image", "a.png", "--prompt", "It walks."])
    assert collect_samples(args) == [("a.png", "It walks.")]
    assert (args.seed, args.orbit_cycles, args.resolution, args.fps, args.weights) == (41, 4, 512, 12, None)

    pairs = tmp_path / "pairs.tsv"
    pairs.write_text("# image\tprompt\nimg/a.png\tIt walks.\n\n")
    args = build_parser().parse_args(["--pairs", str(pairs)])
    assert collect_samples(args) == [(str(tmp_path / "img" / "a.png"), "It walks.")]

    # a UTF-8 byte order mark does not end up in the first path
    pairs.write_bytes("﻿a.png\tIt walks.\n".encode("utf-8"))
    assert collect_samples(args) == [(str(tmp_path / "a.png"), "It walks.")]

    # a line without a tab is reported with its line number
    pairs.write_text("a.png\tIt walks.\nb.png It runs.\n")
    with pytest.raises(ValueError, match="line 2"):
        collect_samples(args)


def test_examples():
    from tesla4d.cli import build_parser, collect_samples

    args = build_parser().parse_args(["--pairs", os.path.join(ROOT, "assets", "examples", "examples.tsv")])
    samples = collect_samples(args)
    assert len(samples) == 11
    assert all(os.path.isfile(image) and prompt for image, prompt in samples)


def test_save_ply(tmp_path):
    from plyfile import PlyData
    from tesla4d.representations import Gaussian4D

    n = 64
    g = Gaussian4D(aabb=[-0.5, -0.5, -0.5, 1.0, 1.0, 1.0], device="cpu")
    g._xyz, g._t, g._features_dc = torch.rand(n, 3), torch.rand(n, 1), torch.randn(n, 1, 3)
    g._scaling, g._scaling_t, g._opacity = torch.randn(n, 3), torch.randn(n, 1), torch.randn(n, 1)
    g._rotation, g._rotation_r = torch.randn(n, 4), torch.randn(n, 4)
    g.num_frames = 24
    g.save_ply(str(tmp_path / "g.ply"))

    ply = PlyData.read(str(tmp_path / "g.ply"))
    v = ply["vertex"]
    names = [p.name for p in v.properties]
    assert names[:6] == ["x", "y", "z", "nx", "ny", "nz"]
    assert names[-6:] == ["t", "scale_t", "rot_r_0", "rot_r_1", "rot_r_2", "rot_r_3"]
    assert "num_frames = 24" in ply.comments
    np.testing.assert_allclose(v["x"], g.get_xyz[:, 0].numpy(), rtol=1e-6)
    np.testing.assert_allclose(v["t"], g.get_t[:, 0].numpy(), rtol=1e-6)
    np.testing.assert_allclose(1 / (1 + np.exp(-v["opacity"])), g.get_opacity[:, 0].numpy(), rtol=1e-5)
    np.testing.assert_allclose(np.exp(v["scale_t"]), g.get_scaling_t[:, 0].numpy(), rtol=1e-5)


@needs_backends
def test_weights_not_found(tmp_path):
    from tesla4d import TeslaPipeline

    with pytest.raises(FileNotFoundError, match="does not exist"):
        TeslaPipeline.from_pretrained(str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="pipeline.json"):
        TeslaPipeline.from_pretrained(str(tmp_path))
    (tmp_path / "pipeline.json").write_text(json.dumps({"args": {"models": {"ss_flow_model": "ckpts/ss_flow"}}}))
    with pytest.raises(FileNotFoundError, match="Incomplete"):
        TeslaPipeline.from_pretrained(str(tmp_path))


@needs_backends
def test_preprocess_image():
    from PIL import Image
    from tesla4d.pipeline import TeslaPipeline

    pipeline = SimpleNamespace(rembg_session=None)
    # nothing to crop
    with pytest.raises(ValueError, match="No object"):
        TeslaPipeline.preprocess_image(pipeline, Image.new("RGBA", (64, 64), (0, 0, 0, 0)))

    # a palette image with a transparent background: its transparency is used, so rembg is not needed
    image = Image.new("P", (64, 64), 0)
    image.putpalette([0, 0, 0, 255, 0, 0] + [0] * 762)
    image.paste(1, (16, 16, 48, 48))
    image.info["transparency"] = 0
    output = np.array(TeslaPipeline.preprocess_image(pipeline, image))
    assert output.shape == (518, 518, 3) and pipeline.rembg_session is None
    assert tuple(output[259, 259]) == (255, 0, 0) and tuple(output[5, 5]) == (0, 0, 0)


@pytest.mark.skipif(not HAS_WEIGHTS, reason="weights not downloaded")
def test_pipeline_json():
    with open(os.path.join(WEIGHTS, "pipeline.json")) as f:
        args = json.load(f)["args"]
    assert args["models"] == {name: f"ckpts/{ckpt}" for name, (ckpt, _) in CKPTS.items()}
    expected = {"steps": 25, "cfg_strength": 5.0, "cfg_interval": [0.5, 1.0], "rescale_t": 3.0}
    assert args["ss_sampler_params"] == args["slat_sampler_params"] == expected
    assert args["image_cond_model"] == "dinov2_vitl14_reg"
    assert args["text_cond_model"] == "openai/clip-vit-large-patch14"


@needs_backends
@pytest.mark.skipif(not HAS_WEIGHTS, reason="weights not downloaded")
def test_strict_load():
    from tesla4d import models

    loaded = {}
    for name, (ckpt, num_params) in CKPTS.items():
        loaded[name] = models.from_pretrained(os.path.join(WEIGHTS, "ckpts", ckpt))
        assert abs(sum(p.numel() for p in loaded[name].parameters()) - num_params) < 0.01e6

    # The fixed buffers stored with the weights are reproduced by the code: the (t, x, y, z) position embedding
    # of the Temporal SS DiT and the initial Gaussian offsets of the 4DGS decoder.
    for name, buffer in [("ss_flow_model", "pos_emb"), ("slat_decoder", "offset_perturbation")]:
        with open(os.path.join(WEIGHTS, "ckpts", f"{CKPTS[name][0]}.json")) as f:
            config = json.load(f)
        fresh = getattr(models, config["name"])(**config["args"])
        torch.testing.assert_close(getattr(fresh, buffer), getattr(loaded[name], buffer), rtol=0, atol=1e-5)


@needs_backends
@pytest.mark.skipif(not (HAS_WEIGHTS and torch.cuda.is_available()), reason="needs the weights and a GPU")
def test_generate():
    from PIL import Image
    from tesla4d import TeslaPipeline
    from tesla4d.rendering import render_fixed_view_video

    pipeline = TeslaPipeline.from_pretrained(WEIGHTS).cuda()
    image = Image.open(os.path.join(ROOT, "assets", "examples", "trex.webp"))
    outputs = pipeline.run(image, PROMPT, ss_sampler_params={"steps": 5}, slat_sampler_params={"steps": 5}, verbose=False)
    gaussians, voxels = outputs["gaussians"], outputs["voxels"]
    assert len(voxels) == gaussians.num_frames == 24
    assert gaussians.num_gaussians == 32 * sum(len(v) for v in voxels)
    assert torch.isfinite(gaussians.get_xyz).all()

    frames = render_fixed_view_video(gaussians, verbose=False)
    assert len(frames) == 24 and frames[0].shape == (512, 512, 3)
    assert (frames[0] < 250).any()

    # Timesteps without voxels: an empty last timestep is decoded to no Gaussians; no voxels at all is an error.
    cond, neg_cond = pipeline.get_cond(outputs["image"], PROMPT)
    empty = voxels[0][:0]
    slat, frame_layout = pipeline.sample_slat(cond, neg_cond, voxels[:23] + [empty], {"steps": 2}, verbose=False)
    gaussians = pipeline.decode_slat(slat, frame_layout)
    assert gaussians.num_frames == 24 and gaussians.frame_ranges[-1][0] == gaussians.frame_ranges[-1][1]
    with pytest.raises(RuntimeError, match="no voxels"):
        pipeline.sample_slat(cond, neg_cond, [empty] * 24, {"steps": 2}, verbose=False)
