"""Torch-free frozen-decoder residual moments and normal-only amplitude alignment."""
from __future__ import annotations

import numpy as np


def fit_statistics(sums, count, shrinkage):
    if count < 2 or not 0 < shrinkage <= 1:
        raise ValueError("nonempty normal population and positive shrinkage required")
    sf, sp, sff, spp, sfp = [np.asarray(sums[n], np.float64) for n in ("f", "p", "ff", "pp", "fp")]
    if any(v.shape != sf.shape or not np.isfinite(v).all() for v in (sf, sp, sff, spp, sfp)) or sf.ndim != 2:
        raise ValueError("invalid per-group sufficient statistics")
    denominator = spp.sum(axis=1)
    if np.any(denominator <= 0):
        raise ValueError("collapsed decoder output")
    alpha = sfp.sum(axis=1) / denominator
    if np.any(alpha <= 0) or not np.isfinite(alpha).all():
        raise ValueError("invalid normal alignment scalar")
    mu = (sf - alpha[:, None] * sp) / count
    second = (sff - 2 * alpha[:, None] * sfp + alpha[:, None] ** 2 * spp) / count
    raw_variance = second - mu ** 2
    variance = np.maximum(raw_variance, 0)
    pooled = variance.mean(axis=1, keepdims=True)
    scale = (1 - shrinkage) * variance + shrinkage * pooled
    if not np.isfinite(scale).all() or np.any(scale <= 0) or np.any(second.mean(axis=1) <= 0):
        raise ValueError("degenerate normal residual variance")
    return {"alpha": alpha, "mu": mu, "variance": variance, "denominator": scale,
            "fit_l2_mean": np.array(second.mean()), "fit_z_mean": np.array((variance / scale).mean()),
            "negative_variance_entries_before_clamp": np.array((raw_variance < 0).sum(), dtype=np.int64)}


def numpy_scores(features, predictions, fitted):
    r = np.asarray(features, np.float64) - fitted["alpha"][:, None, None] * np.asarray(predictions, np.float64)
    return {"aligned_l2": (r ** 2).mean(axis=(0, 2)),
            "residual_z": ((r - fitted["mu"][:, None]) ** 2 / fitted["denominator"][:, None]).mean(axis=(0, 2))}
