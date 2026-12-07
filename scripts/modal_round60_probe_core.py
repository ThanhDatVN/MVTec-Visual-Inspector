"""Predeclared normal/synthetic interventions and native teacher diagnostics for R60."""
from __future__ import annotations

import numpy as np


def box_for(shape, fraction, side):
    h, w = shape[:2]
    cx, cy = int(w * fraction[0]), int(h * fraction[1])
    x, y = max(0, min(w - side, cx - side // 2)), max(0, min(h - side, cy - side // 2))
    if side <= 0 or side > min(h, w):
        raise ValueError("intervention exceeds original")
    return x, y, x + side, y + side


def perturb(image, box):
    x0, y0, x1, y1 = box
    value = image.copy()
    checker = ((np.indices((y1 - y0, x1 - x0)).sum(0) % 2) * 2 - 1) * 16
    value[y0:y1, x0:x1] = np.clip(value[y0:y1, x0:x1].astype(np.int16) + checker[:, :, None], 0, 255).astype(np.uint8)
    return value


def roi_box(shape, fraction, side=256):
    x0, y0, _, _ = box_for(shape, fraction, side)
    x0, y0 = x0 // 16 * 16, y0 // 16 * 16
    return x0, y0, x0 + side, y0 + side


def supports(grid, box):
    gw, gh = grid
    x0, y0, x1, y1 = box
    yy, xx = np.indices((gh, gw))
    local = (xx * 16 < x1) & ((xx + 1) * 16 > x0) & (yy * 16 < y1) & ((yy + 1) * 16 > y0)
    xmin, xmax, ymin, ymax = x0 // 16, (x1 - 1) // 16, y0 // 16, (y1 - 1) // 16
    halo = (xx >= xmin - 1) & (xx <= xmax + 1) & (yy >= ymin - 1) & (yy <= ymax + 1) & ~local
    off = ~(local | halo)
    return {"local": local.ravel(), "halo": halo.ravel(), "off": off.ravel()}


def feature_maps(model, image, layers):
    import torch

    from inspector.data.transforms import ImageTransform

    h, w = image.shape[:2]
    padded = np.pad(image, ((0, (-h) % 16), (0, (-w) % 16), (0, 0)), mode="edge")
    ph, pw = padded.shape[:2]
    x = torch.as_tensor(ImageTransform(mode="none", long_side=None).normalize_image(padded)[None], device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        values = model.forward_intermediates(x, indices=layers, norm=True, output_fmt="NCHW", intermediates_only=True)
    if len(values) != len(layers) or any(tuple(f.shape) != (1, 4096, ph // 16, pw // 16) or not torch.isfinite(f).all() for f in values):
        raise ValueError("native rectangular teacher features invalid")
    return {str(i): f[0].permute(1, 2, 0).reshape(-1, 4096) for i, f in zip(layers, values)}, (pw // 16, ph // 16)


def sampled_centered(x, n=128):
    import torch

    indices = torch.linspace(0, len(x) - 1, n, device=x.device).long()
    mean = x.float().mean(0)
    return x[indices].float() - mean


def variance_diagnostic(x, basis, random_basis, ranks):
    import torch

    x = x.float()
    x = x - x.mean(0)
    total = x.square().sum().clamp_min(1e-20)
    gram = x @ x.T
    rank = float(gram.trace().square() / gram.square().sum().clamp_min(1e-20))
    return {"participation_ratio": rank, "tokens": len(x), "projection_fraction":
            {str(r): {"pooled": float((x @ basis[:, :r]).square().sum() / total),
                      "random": float((x @ random_basis[:, :r]).square().sum() / total)} for r in ranks},
            "finite": bool(torch.isfinite(total))}


def response(before, after, grid, box, bases, ranks):
    import torch
    import torch.nn.functional as F

    masks = {n: torch.as_tensor(m, device="cuda") for n, m in supports(grid, box).items()}
    rows = {}
    for layer in before:
        a, b = before[layer].float(), after[layer].float()
        delta = b - a
        cosine = (1 - F.cosine_similarity(a, b, dim=-1)).clamp_min(0)
        energy = delta.square().sum(-1)
        stats = {n: {"tokens": int(m.sum()), "cosine_mean": float(cosine[m].mean()),
                     "delta_l2_mean": float(energy[m].sqrt().mean())} for n, m in masks.items()}
        local = delta[masks["local"]]
        total = local.square().sum().clamp_min(1e-20)
        retained = {str(r): float((1 - (local @ bases[layer][:, :r]).square().sum() / total).clamp(0, 1)) for r in ranks}
        rows[layer] = {"support": stats, "local_delta_energy_retained": retained}
    return rows


def procedural(size, seed, mode):
    import cv2

    w, h = size
    if mode == "flat":
        return np.full((h, w, 3), 128, np.uint8)
    x = np.random.default_rng(seed).integers(112, 145, (h, w, 3), dtype=np.uint8)
    return cv2.GaussianBlur(x, (33, 33), 0) if mode == "blur" else x
