"""TESLA: Native 4D Gaussian Splatting Generation with Temporally Structured Latents."""
__version__ = "1.0.0"

__all__ = ["TeslaPipeline"]


def __getattr__(name):
    # Imported on first use, so that the CLI and light submodules do not load the CUDA dependencies.
    if name == "TeslaPipeline":
        from .pipeline import TeslaPipeline
        return TeslaPipeline
    raise AttributeError(f"module {__name__} has no attribute {name}")
