"""Image-wise residual location: lower median of a fixed spatial block partition."""
from __future__ import annotations


def bounds(grid, parts):
    w, h = grid
    if min(w, h, parts) < 1:
        raise ValueError("positive rectangular grid required")
    ny, nx = min(parts, h), min(parts, w)
    return [(y * h // ny, (y + 1) * h // ny, x * w // nx, (x + 1) * w // nx)
            for y in range(ny) for x in range(nx)]


def numpy_location(residual, grid, parts=8):
    import numpy as np

    b, n, c = residual.shape
    w, h = grid
    if n != w * h:
        raise ValueError("token count differs from rectangular grid")
    image = np.asarray(residual).reshape(b, h, w, c)
    means = np.stack([image[:, y0:y1, x0:x1].mean(axis=(1, 2)) for y0, y1, x0, x1 in bounds(grid, parts)], axis=1)
    k = (means.shape[1] - 1) // 2
    return np.partition(means, k, axis=1)[:, k]


def torch_location(residual, grid, parts=8):
    import torch

    b, n, c = residual.shape
    w, h = grid
    if n != w * h:
        raise ValueError("token count differs from rectangular grid")
    image = residual.reshape(b, h, w, c)
    means = torch.stack([image[:, y0:y1, x0:x1].mean(dim=(1, 2)) for y0, y1, x0, x1 in bounds(grid, parts)], dim=1)
    return means.median(dim=1).values
