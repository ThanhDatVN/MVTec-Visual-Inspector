"""Research-only native geometry, indexed NN and matched mask decoder factory."""

from __future__ import annotations

from modal_round2_common import axis_windows, normal_selection


def roles(ids, category, seed=0):
    selected = normal_selection(ids, category, seed, 96)
    return {'bank': selected[:48], 'head_train': selected[48:80], 'head_holdout': selected[80:]}


def windows(height, width, tile=1024, overlap=256):
    return [(y, x) for y in axis_windows(height, tile, overlap) for x in axis_windows(width, tile, overlap)]


def crop_window(image, window, tile=1024):
    import numpy as np

    y, x = window
    cropped = image[y[0]:y[1], x[0]:x[1]]
    if min(cropped.shape[:2]) <= 0:
        raise ValueError('empty native tile')
    return np.pad(cropped, ((0, tile - cropped.shape[0]), (0, tile - cropped.shape[1]), (0, 0)),
                  mode='reflect' if min(cropped.shape[:2]) > 1 else 'edge')


def indexed_nn(queries, bank, mean, norms, query_chunk=256, bank_chunk=512):
    """Match the frozen TiledKNN distance arithmetic while retaining argmin."""
    import torch

    q = queries - mean
    qn = q.float().square().sum(1)
    best = torch.full((len(q),), float('inf'), device=q.device)
    index = torch.full((len(q),), -1, dtype=torch.long, device=q.device)
    for a in range(0, len(q), query_chunk):
        qa = q[a:a + query_chunk]
        for b in range(0, len(bank), bank_chunk):
            cross = torch.mm(qa, bank[b:b + bank_chunk].T, out_dtype=torch.float32) if q.is_cuda else qa.float() @ bank[b:b + bank_chunk].float().T
            d2 = qn[a:a + len(qa), None] + norms[None, b:b + bank_chunk] - 2 * cross
            values, local = d2.min(1)
            previous = best[a:a + len(qa)]
            index[a:a + len(qa)] = torch.where(values < previous, local + b, index[a:a + len(qa)])
            best[a:a + len(qa)] = torch.minimum(previous, values)
    if (index < 0).any() or not torch.isfinite(best).all():
        raise ValueError('nearest-reference search produced invalid distances')
    return best.clamp_min(0).sqrt(), index, q


def decoder(input_channels):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def block(source, target):
        return nn.Sequential(nn.Conv2d(source, target, 3, padding=1), nn.GroupNorm(8, target), nn.ReLU())

    class MaskDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.projections = nn.ModuleList([nn.Conv2d(input_channels, 64, 1) for _ in range(4)])
            self.coarse = block(256, 64)
            self.wrn2 = nn.Conv2d(512, 32, 1)
            self.wrn1 = nn.Conv2d(256, 16, 1)
            self.up2, self.up1, self.fine = block(96, 64), block(80, 32), block(35, 16)
            self.output = nn.Conv2d(16, 1, 1)

        def forward(self, residuals, wrn1, wrn2, rgb):
            x = self.coarse(torch.cat([project(r) for project, r in zip(self.projections, residuals)], 1))
            x = F.interpolate(x, size=wrn2.shape[-2:], mode='bilinear', align_corners=False)
            x = self.up2(torch.cat([x, self.wrn2(wrn2)], 1))
            x = F.interpolate(x, size=wrn1.shape[-2:], mode='bilinear', align_corners=False)
            x = self.up1(torch.cat([x, self.wrn1(wrn1)], 1))
            size = (rgb.shape[-2] // 2, rgb.shape[-1] // 2)
            x = F.interpolate(x, size=size, mode='bilinear', align_corners=False)
            rgb = F.interpolate(rgb, size=size, mode='bilinear', align_corners=False)
            return self.output(self.fine(torch.cat([x, rgb], 1)))

    return MaskDecoder()
