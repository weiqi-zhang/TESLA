import contextlib
import json
import os
import re
from typing import *
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from . import models
from .modules import sparse as sp
from .representations import Gaussian4D
from .samplers import FlowEulerGuidanceIntervalSampler


# DINOv2 code from torch.hub, pinned to the commit the release was tested with (main as of June 2026).
DINOV2_HUB_REPO = 'facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8'


def _is_hf_repo_id(path: str) -> bool:
    return re.fullmatch(r'[A-Za-z0-9][\w.-]*/[\w.-]+', path) is not None


class TeslaPipeline:
    """
    TESLA image + text -> 4D Gaussian Splatting pipeline.

    1. The Temporal SS DiT generates the sparse structure of every timestep; the TRELLIS sparse structure
       decoder turns each timestep into active voxels of a 64^3 grid.
    2. The Temporal SLat DiT generates a latent feature for every active voxel of every timestep.
    3. The native 4DGS decoder maps the latent sequence to 4D Gaussians.

    Args:
        models: `ss_flow_model`, `ss_decoder`, `slat_flow_model` and `slat_decoder`.
        ss_sampler_params: default sampler parameters of stage 1.
        slat_sampler_params: default sampler parameters of stage 2.
        slat_normalization: mean and std of the structured latents.
        image_cond_model: name of the DINOv2 model in torch.hub.
        text_cond_model: name or path of the CLIP text model.
    """
    def __init__(
        self,
        models: Dict[str, nn.Module],
        ss_sampler_params: dict,
        slat_sampler_params: dict,
        slat_normalization: dict,
        image_cond_model: str = 'dinov2_vitl14_reg',
        text_cond_model: str = 'openai/clip-vit-large-patch14',
    ):
        self.models = models
        for model in self.models.values():
            model.eval()
        self.sampler = FlowEulerGuidanceIntervalSampler()
        self.ss_sampler_params = ss_sampler_params
        self.slat_sampler_params = slat_sampler_params
        self.slat_normalization = slat_normalization
        self.rembg_session = None
        self._init_image_cond_model(image_cond_model)
        self._init_text_cond_model(text_cond_model)

    @staticmethod
    def from_pretrained(path: str, **overrides) -> "TeslaPipeline":
        """
        Load the pipeline from a local directory or a Hugging Face repository (`user/repo`) containing `pipeline.json`.

        Args:
            path: the directory or repository.
            **overrides: replace entries of `pipeline.json`, e.g. `text_cond_model='/local/clip-vit-large-patch14'`.
        """
        local = os.path.isdir(path)
        if local:
            config_file = os.path.join(path, "pipeline.json")
            if not os.path.isfile(config_file):
                raise FileNotFoundError(
                    f"{os.path.abspath(config_file)} not found. Download the TESLA weights into this directory, "
                    "see the Weights section of the README.")
        elif _is_hf_repo_id(path):
            from huggingface_hub import hf_hub_download
            config_file = hf_hub_download(path, "pipeline.json")
        else:
            raise FileNotFoundError(
                f"TESLA weights not found: {os.path.abspath(path)} does not exist. Download them as described in the "
                "Weights section of the README, or give the directory or Hugging Face repository that holds them "
                "(--weights in tesla-generate).")
        with open(config_file, 'r') as f:
            args = {**json.load(f)['args'], **overrides}

        if local:
            missing = [f"{model_path}.{ext}" for model_path in args['models'].values() for ext in ('json', 'safetensors')
                       if not os.path.isfile(os.path.join(path, f"{model_path}.{ext}"))]
            if missing:
                raise FileNotFoundError(f"Incomplete TESLA weights in {os.path.abspath(path)}: missing {', '.join(missing)}.")
        _models = {name: models.from_pretrained(f"{path}/{model_path}") for name, model_path in args['models'].items()}

        return TeslaPipeline(
            models=_models,
            ss_sampler_params=args['ss_sampler_params'],
            slat_sampler_params=args['slat_sampler_params'],
            slat_normalization=args['slat_normalization'],
            image_cond_model=args['image_cond_model'],
            text_cond_model=args['text_cond_model'],
        )

    @property
    def device(self) -> torch.device:
        return next(self.models['ss_flow_model'].parameters()).device

    def to(self, device: torch.device) -> "TeslaPipeline":
        for model in self.models.values():
            model.to(device)
        self.text_cond_model.to(device)
        return self

    def cuda(self) -> "TeslaPipeline":
        return self.to(torch.device("cuda"))

    def _init_image_cond_model(self, name: str):
        dinov2_model = torch.hub.load(DINOV2_HUB_REPO, name, pretrained=True, skip_validation=True)
        dinov2_model.eval()
        self.models['image_cond_model'] = dinov2_model
        self.image_cond_model_transform = transforms.Compose([
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _init_text_cond_model(self, name: str):
        from transformers import AutoTokenizer, CLIPTextModel
        self.text_cond_model = CLIPTextModel.from_pretrained(name).eval()
        self.text_tokenizer = AutoTokenizer.from_pretrained(name)

    def preprocess_image(self, input: Image.Image) -> Image.Image:
        """
        Crop the object and resize to 518x518. The background is removed with rembg unless the image
        has an alpha channel.
        """
        if input.mode in ('P', 'LA', 'PA') or 'transparency' in input.info:
            input = input.convert('RGBA')
        has_alpha = False
        if input.mode == 'RGBA':
            alpha = np.array(input)[:, :, 3]
            if not np.all(alpha == 255):
                has_alpha = True
        if has_alpha:
            output = input
        else:
            import rembg
            input = input.convert('RGB')
            max_size = max(input.size)
            scale = min(1, 1024 / max_size)
            if scale < 1:
                input = input.resize((int(input.width * scale), int(input.height * scale)), Image.Resampling.LANCZOS)
            if self.rembg_session is None:
                self.rembg_session = rembg.new_session('u2net')
            output = rembg.remove(input, session=self.rembg_session)
        output_np = np.array(output)
        alpha = output_np[:, :, 3]
        bbox = np.argwhere(alpha > 0.8 * 255)
        if len(bbox) == 0:
            raise ValueError("No object found in the image: its alpha channel, or the mask computed by rembg, is empty. "
                             "Use an image of a single object on a plain background.")
        bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])
        center = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        size = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
        size = int(size * 1.2)
        bbox = center[0] - size // 2, center[1] - size // 2, center[0] + size // 2, center[1] + size // 2
        output = output.crop(bbox)  # type: ignore
        output = output.resize((518, 518), Image.Resampling.LANCZOS)
        output = np.array(output).astype(np.float32) / 255
        output = output[:, :, :3] * output[:, :, 3:4]
        output = Image.fromarray((output * 255).astype(np.uint8))
        return output

    @torch.no_grad()
    def encode_image(self, images: List[Image.Image]) -> torch.Tensor:
        """
        DINOv2 tokens (CLS, registers and patches) of the images, layer-normalized.
        """
        images = [i.resize((518, 518), Image.LANCZOS) for i in images]
        images = [np.array(i.convert('RGB')).astype(np.float32) / 255 for i in images]
        images = [torch.from_numpy(i).permute(2, 0, 1).float() for i in images]
        images = torch.stack(images).to(self.device)
        images = self.image_cond_model_transform(images).to(self.device)
        features = self.models['image_cond_model'](images, is_training=True)['x_prenorm']
        patchtokens = F.layer_norm(features, features.shape[-1:])
        return patchtokens

    @torch.no_grad()
    def encode_text(self, prompts: List[str]) -> torch.Tensor:
        """
        CLIP text tokens of the prompts.
        """
        device = next(self.text_cond_model.parameters()).device
        encoding = self.text_tokenizer(prompts, max_length=77, padding='max_length', truncation=True, return_tensors='pt')
        return self.text_cond_model(input_ids=encoding['input_ids'].to(device)).last_hidden_state

    def get_cond(self, image: Image.Image, prompt: str) -> Tuple[dict, dict]:
        """
        Conditioning and negative conditioning for classifier-free guidance: zero image tokens and the
        tokens of the empty prompt.
        """
        image_cond = self.encode_image([image])
        text_cond = self.encode_text([prompt])
        cond = {'image_cond': image_cond, 'text_cond': text_cond}
        neg_cond = {'image_cond': torch.zeros_like(image_cond), 'text_cond': self.encode_text([''])}
        return cond, neg_cond

    @torch.no_grad()
    def sample_sparse_structure(self, cond: dict, neg_cond: dict, sampler_params: dict = {}, verbose: bool = True) -> List[torch.Tensor]:
        """
        Stage 1. Returns, for each timestep, the [N_k, 4] coordinates (batch index, x, y, z) of the active voxels.
        """
        flow_model = self.models['ss_flow_model']
        reso = flow_model.resolution
        noise = torch.randn(1, flow_model.num_frames, flow_model.in_channels, reso, reso, reso).to(self.device)
        sampler_params = {**self.ss_sampler_params, **sampler_params}
        z_s = self.sampler.sample(flow_model, noise, cond, neg_cond, **sampler_params, verbose=verbose)

        decoder = self.models['ss_decoder']
        return [torch.argwhere(decoder(z_s[:, i]) > 0)[:, [0, 2, 3, 4]].int() for i in range(flow_model.num_frames)]

    @torch.no_grad()
    def sample_slat(
        self,
        cond: dict,
        neg_cond: dict,
        voxels: List[torch.Tensor],
        sampler_params: dict = {},
        verbose: bool = True,
    ) -> Tuple[sp.SparseTensor, List[slice]]:
        """
        Stage 2. Returns the structured latents of all timesteps and the slice of rows of each timestep.
        """
        frame_layout = []
        start = 0
        for v in voxels:
            frame_layout.append(slice(start, start + v.shape[0]))
            start += v.shape[0]
        coords = torch.cat(voxels, dim=0)
        if coords.shape[0] == 0:
            raise RuntimeError("Stage 1 generated no voxels. Try another seed or reference image.")

        flow_model = self.models['slat_flow_model']
        noise = sp.SparseTensor(
            feats=torch.randn(coords.shape[0], flow_model.in_channels).to(self.device),
            coords=coords,
        )
        sampler_params = {**self.slat_sampler_params, **sampler_params}
        slat = self.sampler.sample(flow_model, noise, cond, neg_cond, **sampler_params, verbose=verbose, frame_layout=frame_layout)

        std = torch.tensor(self.slat_normalization['std'])[None].to(slat.device)
        mean = torch.tensor(self.slat_normalization['mean'])[None].to(slat.device)
        slat = slat * std + mean
        return slat, frame_layout

    @torch.no_grad()
    def decode_slat(self, slat: sp.SparseTensor, frame_layout: List[slice]) -> Gaussian4D:
        """
        Stage 3. Decode the structured latents of all timesteps to 4D Gaussians.
        """
        slat = sp.SparseTensor(feats=slat.feats, coords=slat.coords)   # without the caches of the sampling steps
        return self.models['slat_decoder'](slat, [frame_layout])[0]

    @torch.no_grad()
    def run(
        self,
        image: Image.Image,
        prompt: str,
        seed: int = 41,
        ss_sampler_params: dict = {},
        slat_sampler_params: dict = {},
        preprocess_image: bool = True,
        verbose: bool = True,
    ) -> dict:
        """
        Generate 4D Gaussians from an image and a motion prompt.

        Args:
            image: the reference image (RGBA, or RGB with the background removed by rembg).
            prompt: a sentence describing the motion.
            seed: random seed. Each stage starts from this seed.
            ss_sampler_params, slat_sampler_params: overrides of the sampler parameters of stage 1 and 2.
            preprocess_image: whether to crop the object and resize the image.

        Returns:
            dict with `gaussians` (Gaussian4D), `voxels` (per-timestep voxel coordinates) and `image`
            (the preprocessed image).
        """
        if preprocess_image:
            image = self.preprocess_image(image)
        # Launch the CUDA kernels (sparse convolutions, attention) on the GPU that holds the models.
        with torch.cuda.device(self.device) if self.device.type == 'cuda' else contextlib.nullcontext():
            cond, neg_cond = self.get_cond(image, prompt)

            torch.manual_seed(seed)
            voxels = self.sample_sparse_structure(cond, neg_cond, ss_sampler_params, verbose=verbose)

            torch.manual_seed(seed)
            slat, frame_layout = self.sample_slat(cond, neg_cond, voxels, slat_sampler_params, verbose=verbose)
            gaussians = self.decode_slat(slat, frame_layout)

        return {'gaussians': gaussians, 'voxels': voxels, 'image': image}
