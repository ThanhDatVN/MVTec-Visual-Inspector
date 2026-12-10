"""Deterministic bounded random-walk refinement with uniform or RGB affinities."""
from __future__ import annotations

import numpy as np


def refine(score, mode, *, guide=None, radius=2, iterations=3, alpha=.5, color_sigma=.1):
    score = np.asarray(score)
    if score.dtype != np.float32 or score.ndim != 2 or not np.isfinite(score).all():
        raise ValueError("finite two-dimensional F32 score required")
    if mode not in ("uniform", "rgb") or radius < 0 or iterations < 1 or not 0 < alpha < 1 or color_sigma <= 0:
        raise ValueError("invalid diffusion policy")
    if mode == "rgb":
        guide = np.asarray(guide)
        if guide.dtype != np.float32 or guide.shape != (*score.shape, 3) or not np.isfinite(guide).all():
            raise ValueError("aligned finite F32 RGB guidance required")
    h, w = score.shape
    degree = np.zeros_like(score)
    edges = []
    sigma2 = np.float32(color_sigma*color_sigma)
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            y0, y1, x0, x1 = max(0, -dy), min(h, h-dy), max(0, -dx), min(w, w-dx)
            if y0 >= y1 or x0 >= x1:
                continue
            p = (slice(y0, y1), slice(x0, x1))
            q = (slice(y0+dy, y1+dy), slice(x0+dx, x1+dx))
            if mode == "rgb":
                delta = guide[p]-guide[q]
                distance = delta[..., 0]*delta[..., 0]+delta[..., 1]*delta[..., 1]+delta[..., 2]*delta[..., 2]
                weight = np.float32(1)/(np.float32(1)+distance/sigma2)
            else:
                weight = np.float32(1)
            degree[p] += weight
            edges.append((p, q, weight))
    assert (degree >= 1).all()
    original, current = score.copy(), score.copy()
    mix, anchor = np.float32(alpha), np.float32(1-alpha)
    for _ in range(iterations):
        total = np.zeros_like(score)
        for p, q, weight in edges:
            total[p] += weight*current[q]
        current = anchor*original+mix*(total/degree)
    if not np.isfinite(current).all():
        raise ValueError("non-finite diffusion result")
    return current


def rgb_guidance(image, shape):
    import cv2

    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("native uint8 RGB required")
    return cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)/np.float32(255)
