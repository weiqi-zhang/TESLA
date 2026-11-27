import json
import os
import importlib
import torch.nn as nn


__attributes = {
    'SparseStructureDecoder': 'ss_decoder',
    'TemporalSSFlowModel': 'temporal_ss_flow',
    'TemporalSLatFlowModel': 'temporal_slat_flow',
    'SLat4DGaussianDecoder': 'decoder_4dgs',
}

__all__ = list(__attributes.keys()) + ['from_pretrained']


def __getattr__(name):
    if name not in globals():
        if name in __attributes:
            module = importlib.import_module(f".{__attributes[name]}", __name__)
            globals()[name] = getattr(module, name)
        else:
            raise AttributeError(f"module {__name__} has no attribute {name}")
    return globals()[name]


def from_pretrained(path: str) -> nn.Module:
    """
    Load a model from `{path}.json` (name and constructor arguments) and `{path}.safetensors` (weights).

    Args:
        path: a local path, or `{hf_user}/{hf_repo}/{path_in_repo}` on the Hugging Face Hub.
    """
    from safetensors.torch import load_file

    config_file, model_file = f"{path}.json", f"{path}.safetensors"
    if os.path.exists(config_file) or os.path.exists(model_file) or path.startswith(('/', '.', '~')):
        missing = [f for f in (config_file, model_file) if not os.path.isfile(f)]
        if missing:
            raise FileNotFoundError(f"Model files not found: {', '.join(missing)}")
    else:
        from huggingface_hub import hf_hub_download
        path_parts = path.split('/')
        repo_id = f'{path_parts[0]}/{path_parts[1]}'
        model_name = '/'.join(path_parts[2:])
        config_file = hf_hub_download(repo_id, f"{model_name}.json")
        model_file = hf_hub_download(repo_id, f"{model_name}.safetensors")

    with open(config_file, 'r') as f:
        config = json.load(f)
    model = __getattr__(config['name'])(**config['args'])
    model.load_state_dict(load_file(model_file))
    return model
