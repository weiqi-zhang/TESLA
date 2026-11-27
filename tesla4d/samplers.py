from typing import *
import numpy as np
import torch
from tqdm import tqdm


class FlowEulerGuidanceIntervalSampler:
    """
    Euler sampler for rectified-flow models, with classifier-free guidance applied for t inside `cfg_interval`
    (adapted from TRELLIS, MIT License).
    """
    @staticmethod
    def _inference_model(model, x_t, t: float, cond: dict, **kwargs):
        t = torch.tensor([1000 * t] * x_t.shape[0], device=x_t.device, dtype=torch.float32)
        return model(x_t, t, **cond, **kwargs)

    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond: dict,
        neg_cond: dict,
        steps: int = 50,
        rescale_t: float = 1.0,
        cfg_strength: float = 3.0,
        cfg_interval: Tuple[float, float] = (0.0, 1.0),
        verbose: bool = True,
        **kwargs
    ):
        """
        Generate samples from the model using Euler method.

        Args:
            model: The model to sample from.
            noise: The initial noise (a tensor or a SparseTensor).
            cond: conditioning keyword arguments of the model.
            neg_cond: negative (unconditional) keyword arguments of the model.
            steps: The number of steps to sample.
            rescale_t: The rescale factor for t.
            cfg_strength: The strength of classifier-free guidance.
            cfg_interval: The interval of t in which guidance is applied.
            verbose: If True, show a progress bar.
            **kwargs: Additional arguments for the model.

        Returns:
            The sample at t = 0.
        """
        sample = noise
        t_seq = np.linspace(1, 0, steps + 1)
        t_seq = rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)
        for t, t_prev in tqdm(list(zip(t_seq[:-1], t_seq[1:])), desc="Sampling", disable=not verbose):
            if cfg_interval[0] <= t <= cfg_interval[1]:
                pred = self._inference_model(model, sample, t, cond, **kwargs)
                neg_pred = self._inference_model(model, sample, t, neg_cond, **kwargs)
                pred_v = (1 + cfg_strength) * pred - cfg_strength * neg_pred
            else:
                pred_v = self._inference_model(model, sample, t, cond, **kwargs)
            sample = sample - (t - t_prev) * pred_v
        return sample
