"""Experimental morphology; prototype only, with no public-model accuracy claim."""

from __future__ import annotations

import numpy as np


def erode_preserving_components(mask, radius):
    """Keep the original component only when erosion would delete all of it."""
    import cv2

    from inspector.postproc.binarize import erode

    mask = np.asarray(mask, dtype=bool)
    eroded = erode(mask, radius)
    if radius <= 0 or not mask.any():
        return eroded
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    survived = np.bincount(labels[eroded], minlength=n) > 0
    restore = ~survived
    restore[0] = False
    return eroded | restore[labels]


def apply_preserving_components(anomaly_map, tau, rule):
    """Same MaskRule arithmetic except component-preserving erosion.

    Small normal specks may also survive; holdout/FPR safeguards are required.
    No test label, category identifier or per-image fitted parameter is used.
    """
    from inspector.postproc.binarize import fill_holes, oriented_closing, remove_small

    small = rule.work_map(anomaly_map)
    mask = small > tau
    if mask.any():
        mask = oriented_closing(mask, rule.closing_radius, rule.closing_angles)
        mask &= small > rule.lower * tau
        if rule.fill:
            mask = fill_holes(mask)
        mask = erode_preserving_components(mask, rule.erosion)
        mask = remove_small(mask, rule.min_area)
    if rule.mark > 0 and not mask.any() and small.max() > rule.mark * tau:
        mask = np.zeros(small.shape, dtype=bool)
        mask[np.unravel_index(int(np.argmax(small)), small.shape)] = True
    return rule.to_native(mask, anomaly_map.shape)
