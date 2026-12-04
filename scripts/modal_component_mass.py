"""Normal-calibrated component evidence; never creates pixels outside the old mask."""

from __future__ import annotations


def component_evidence(work_score, work_mask, threshold):
    import cv2
    import numpy as np

    score = np.asarray(work_score, np.float64)
    mask = np.asarray(work_mask, bool)
    if score.shape != mask.shape or not np.isfinite(score).all() or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('invalid component evidence geometry/threshold')
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    excess = np.maximum(score / threshold - 1, 0)
    masses = np.bincount(labels.ravel(), weights=excess.ravel(), minlength=count)
    masses[0] = 0
    return labels, masses


def filter_components(work_score, work_mask, threshold, cutoff):
    import numpy as np

    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError('invalid normal evidence cutoff')
    labels, masses = component_evidence(work_score, work_mask, threshold)
    keep = masses > cutoff
    keep[0] = False
    result = keep[labels]
    if np.any(result & ~np.asarray(work_mask, bool)):
        raise ValueError('component filter created pixels')
    return result, masses[1:]
