"""Pure numerical comparisons and measured inference reservations."""
from __future__ import annotations

import math


def relative_rms(actual, expected):
    import numpy as np

    a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Replay geometry or finite values differ")
    return float(np.sqrt(np.mean((a - b) ** 2) / max(1e-12, np.mean(b**2))))


def measured_timeout(profile, images, *, safety=1.5):
    if not profile["passed"] or images < 1 or safety < 1:
        raise ValueError("Invalid measured inference allocation")
    values = [profile["load_seconds"], *profile["query_seconds"]]
    if not values or not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("Missing positive measured timings")
    # Query maxima include cold and warm inference, morphology and GPU synchronization.
    seconds = safety * (profile["load_seconds"] + max(profile["query_seconds"]) * images) + 60
    return max(120, 30 * math.ceil(seconds / 30))
