"""Opt-in native feature prefix evaluation, with the established input arithmetic."""
from __future__ import annotations


def feature_maps(model, image, layers):
    import numpy as np
    import torch

    from inspector.data.transforms import ImageTransform

    layers = list(layers)
    if layers != sorted(set(layers)) or not layers or layers[0] < 0:
        raise ValueError("ordered unique intermediate indices required")
    h, w = image.shape[:2]
    padded = np.pad(image, ((0, (-h) % 16), (0, (-w) % 16), (0, 0)), mode="edge")
    ph, pw = padded.shape[:2]
    value = ImageTransform(mode="none", long_side=None).normalize_image(padded)
    tensor = torch.as_tensor(value[None], device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        values = model.forward_intermediates(tensor, indices=layers, norm=True, stop_early=True, output_fmt="NCHW", intermediates_only=True)
    if len(values) != len(layers) or any(tuple(f.shape) != (1, 4096, ph//16, pw//16) or not torch.isfinite(f).all() for f in values):
        raise ValueError("native rectangular feature prefix invalid")
    return {str(i): f[0].permute(1, 2, 0).reshape(-1, 4096) for i, f in zip(layers, values)}, (pw//16, ph//16)
