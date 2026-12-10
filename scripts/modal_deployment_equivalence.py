"""Prospective float16 delivery equivalence, independent of anomaly labels."""
from __future__ import annotations

import numpy as np
from modal_full_protocol import relative_rms


def compare_base(actual, expected, native):
    from inspector.models.base import postprocess_map

    error = relative_rms(actual, expected)
    if np.any(actual < 0) or np.any(expected < 0):
        raise ValueError("nonnegative anomaly maps required")
    a = postprocess_map(actual, input_size=tuple(native), native_size=tuple(native), sigma=0.)
    b = postprocess_map(expected, input_size=tuple(native), native_size=tuple(native), sigma=0.)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or max(float(a.max()), float(b.max())) > 65504:
        raise ValueError("finite float16 delivery required")
    a, b = a.astype(np.float16), b.astype(np.float16)
    ulp = int(np.abs(a.view(np.uint16).astype(np.int32) - b.view(np.uint16).astype(np.int32)).max())
    gates = int(np.count_nonzero((actual >= 1) != (expected >= 1)))
    return {"relative_rms": error, "bit_equal": np.array_equal(actual, expected),
            "maximum_absolute_error": float(np.max(np.abs(actual - expected))),
            "native_float16_maximum_ulp": ulp, "native_float16_unequal_pixels": int(np.count_nonzero(a != b)),
            "fusion_gate_changed_pixels": gates, "historical_1e7_gate_passed": error <= 1e-7,
            "delivery_equivalence_passed": error <= 1e-5 and ulp <= 1 and gates == 0}
