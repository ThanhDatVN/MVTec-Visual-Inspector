"""Research K-means and explicit F64 reprojection; no local Torch import at load."""

from __future__ import annotations


def nearest_centroids(values, centers, chunk=2048):
    import torch

    labels = []
    for start in range(0, len(values), chunk):
        q = values[start : start + chunk].double()
        distances = (
            q.square().sum(1, keepdim=True) + centers.square().sum(1)[None] - 2 * q @ centers.T
        )
        labels.append(distances.argmin(1))
    return torch.cat(labels)


def fit_centroids(values, k=4, iterations=25, seed=0):
    import torch

    values = values.double()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    index = int(torch.randint(len(values), (1,), generator=generator))
    centers = [values[index].clone()]
    distance = (values - centers[0]).square().sum(1)
    for _ in range(1, k):
        index = int(distance.argmax())
        centers.append(values[index].clone())
        distance = torch.minimum(distance, (values - centers[-1]).square().sum(1))
    centers = torch.stack(centers)
    for _ in range(iterations):
        labels = nearest_centroids(values, centers)
        counts = [int((labels == j).sum()) for j in range(k)]
        if min(counts) < 32:
            raise ValueError("empty or undersampled centroid cluster")
        centers = torch.stack([values[labels == j].mean(0) for j in range(k)])
    labels = nearest_centroids(values, centers)
    if not bool(torch.isfinite(centers).all()):
        raise ValueError("nonfinite centers")
    return centers, [int((labels == j).sum()) for j in range(k)]


def residual_grid(raw, fitted, grid, chunk=512):
    """Return [layer, component, grid_h, grid_w], no nearest-centroid query routing."""
    import torch

    layers = []
    for values, spaces in zip(raw, fitted):
        components = []
        for mean, basis in spaces:
            parts = []
            for start in range(0, len(values), chunk):
                centered = values[start : start + chunk].double() - mean
                parts.append((centered - (centered @ basis) @ basis.T).square().sum(1).float())
            components.append(torch.cat(parts).reshape(grid[1], grid[0]))
        layers.append(torch.stack(components))
    result = torch.stack(layers)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("nonfinite component residual")
    return result


def joint_minimum(residuals, scales):
    """Normalize layers, sum within the SAME component, then choose a component."""
    import numpy as np

    r, s = np.asarray(residuals), np.asarray(scales, dtype=np.float64)
    if r.ndim != 4 or s.shape != (r.shape[0],) or min(r.shape) < 1:
        raise ValueError("expected layer/component/height/width and one scale per layer")
    if not np.isfinite(r).all() or not np.isfinite(s).all() or np.any(r < 0) or np.any(s <= 0):
        raise ValueError("invalid residuals/scales")
    return ((r / s[:, None, None, None]).mean(0).min(0)).astype(np.float32)


def to_quarter(values, padded, native):
    import numpy as np
    from ad2_e21_fusion import quarter

    from inspector.models.base import postprocess_map

    full = postprocess_map(
        np.asarray(values, dtype=np.float32), input_size=padded, native_size=padded, sigma=0.0
    )
    result = quarter(full[: native[1], : native[0]])
    if not np.isfinite(result).all() or np.ptp(result) <= 0:
        raise ValueError("constant/nonfinite map")
    return result


def replay_error(actual, expected):
    import numpy as np

    a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("replay geometry/finite mismatch")
    value = float(np.sqrt(np.mean((a - b) ** 2) / max(1e-12, np.mean(b**2))))
    if value > 1e-5:
        raise ValueError(f"H100 global-map replay RMS {value} exceeds 1e-5")
    return value
