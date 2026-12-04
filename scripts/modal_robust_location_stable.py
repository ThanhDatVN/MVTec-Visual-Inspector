"""The identical lower-median statistic, using deterministic stable CUDA sort."""
from __future__ import annotations

from modal_robust_location import bounds, numpy_location  # noqa: F401


def torch_location(residual, grid, parts=8):
    import torch

    b, n, c = residual.shape
    w, h = grid
    if n != w * h:
        raise ValueError("token count differs from rectangular grid")
    image = residual.reshape(b, h, w, c)
    means = torch.stack([image[:, y0:y1, x0:x1].mean(dim=(1, 2)) for y0, y1, x0, x1 in bounds(grid, parts)], dim=1)
    k = (means.shape[1] - 1) // 2
    return means.sort(dim=1, stable=True).values[:, k]
