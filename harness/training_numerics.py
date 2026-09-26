"""Stable masks for right-padded, text-only, no-cache Gemma training."""
import torch


def training_attention_masks(padding_mask, sliding_window):
    """Preserve every real-token attention edge; give padded queries a self edge.

    In a short sequence padded beyond its local attention window, masking
    padding keys creates entirely masked query rows. Some fused SDPA backward
    kernels return NaNs for these rows even with a finite forward loss. The
    self edge is only for padded queries. Real queries still cannot attend to
    padding, so probabilities and gradients for the scored tokens are unchanged
    mathematically. This mask is for full-sequence training without a KV cache.
    """
    valid = padding_mask.bool()
    if valid.ndim != 2 or sliding_window <= 0:
        raise ValueError('expected a [batch, length] mask and positive window')
    if not valid[:, 0].all() or (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError('expected nonempty right-padded sequences')
    pos = torch.arange(valid.shape[1], device=valid.device)
    distance = pos[:, None] - pos[None, :]
    causal = distance >= 0
    keys = valid[:, None, None, :]
    padded_self = (~valid[:, None, :, None]) & (distance == 0)[None, None]
    return {
        'full_attention': (causal[None, None] & keys) | padded_self,
        'sliding_attention': ((causal & (distance < sliding_window))[None, None] & keys) | padded_self,
    }


def nonfinite_gradients(named_parameters):
    checked = [(name, torch.isfinite(param.grad).all()) for name, param in named_parameters if param.grad is not None]
    if not checked:
        return []
    finite = torch.stack([flag for _, flag in checked])
    if finite.all():
        return []
    return [name for (name, _), ok in zip(checked, finite.tolist()) if not ok]
