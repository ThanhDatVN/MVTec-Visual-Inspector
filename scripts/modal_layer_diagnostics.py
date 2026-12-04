"""Fixed operating-point pixel diagnostics, separate from deployment mask metrics."""

from __future__ import annotations


def empty_counts():
    return dict.fromkeys(("images", "pixels", "gt_pixels", "background_pixels", "tp", "fp", "fn"), 0) | {
        "gt_score_sum": 0.0, "background_score_sum": 0.0,
        "fp_distance_bands_le4_le16_le64_over64": [0, 0, 0, 0],
    }


def add_diagnostic(total, native, truth, distance=None, threshold=1.0):
    import numpy as np

    score, gt = np.asarray(native), np.asarray(truth, dtype=bool)
    if score.shape != gt.shape or score.ndim != 2 or not np.isfinite(score).all():
        raise ValueError("invalid diagnostic geometry/finite state")
    pred = score >= threshold
    fp = pred & ~gt
    positive, tp, false_positive = int(gt.sum()), int((pred & gt).sum()), int(fp.sum())
    total["images"] += 1
    total["pixels"] += int(gt.size)
    total["gt_pixels"] += positive
    total["background_pixels"] += int(gt.size) - positive
    total["tp"] += tp
    total["fp"] += false_positive
    total["fn"] += positive - tp
    total["gt_score_sum"] += float(score[gt].sum(dtype=np.float64))
    total["background_score_sum"] += float(score[~gt].sum(dtype=np.float64))
    if distance is not None:
        if np.asarray(distance).shape != gt.shape or not positive:
            raise ValueError("distance requires matching nonempty GT")
        bins = np.bincount(np.searchsorted([4, 16, 64], distance[fp], side="left"), minlength=4)
        for i, value in enumerate(bins):
            total["fp_distance_bands_le4_le16_le64_over64"][i] += int(value)


def finish_diagnostic(total):
    return {
        **total,
        "background_false_positive_rate": total["fp"] / max(1, total["background_pixels"]),
        "positive_pixel_recall": total["tp"] / max(1, total["gt_pixels"]),
        "mean_gt_score": total["gt_score_sum"] / max(1, total["gt_pixels"]),
        "mean_background_score": total["background_score_sum"] / max(1, total["background_pixels"]),
        "anomalous_fp_fraction_over64px": total["fp_distance_bands_le4_le16_le64_over64"][-1] / max(1, total["fp"]),
    }
