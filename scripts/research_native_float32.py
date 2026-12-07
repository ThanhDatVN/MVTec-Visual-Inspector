"""Lossless storage adapter for the native interpolator's F64 container."""
from __future__ import annotations

import numpy as np

from inspector.models.base import postprocess_map


def exact_postprocess_map(*args, **kwargs):
    native = postprocess_map(*args, **kwargs)
    stored = native.astype(np.float32)
    if not np.isfinite(stored).all() or not np.array_equal(native, stored):
        raise ValueError("Native values cannot be stored exactly as float32")
    return stored
