"""CPU-only normal-tail calibration and preregistered supplier/mapping contrasts."""

from __future__ import annotations

from pathlib import PurePosixPath

import numpy as np
from modal_pca_native_fusion_report import decision

ARMS = ("pca_current", "mining_current", "pca_tail", "mining_tail")
SUBSETS = ("all", "regular", "shift")


def normal_tail(records, load_map):
    """Fit native-pixel P95/P99 with the existing 65,536-bin upper-edge rule.

    load_map returns the supplier in its historical P95-normalized units. Two
    streaming passes bound memory to one original; no public map defines bins.
    """
    from inspector.metrics.pixel_level import PixelHistogram
    from inspector.models.base import postprocess_map
    from inspector.postproc.thresholds import pixel_quantile_from_histogram

    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("nonempty unique validation originals required")
    for row in records:
        parts = PurePosixPath(row["id"]).parts
        if len(parts) != 4 or parts[1:3] != ("validation", "good") or row["label"] != 0 or row["mask"] is not None:
            raise ValueError("tail fitting accepts validation/good originals only")
        if len(row["native"]) != 2 or any(not isinstance(v, int) or v <= 0 for v in row["native"]):
            raise ValueError("invalid native geometry")

    def checked(row):
        value = np.asarray(load_map(row), dtype=np.float32)
        if value.ndim != 2 or not value.size or not np.isfinite(value).all():
            raise ValueError("invalid normal supplier map")
        return value

    lo, hi = np.inf, -np.inf
    for row in records:
        value = checked(row)
        lo, hi = min(lo, float(value.min())), max(hi, float(value.max()))
    if not hi > lo:
        raise ValueError("constant normal supplier cannot define a tail")
    hist = PixelHistogram(lo, hi, bins=1 << 16)
    pixels = 0
    for row in records:
        size = tuple(row["native"])
        native = postprocess_map(checked(row), input_size=size, native_size=size, sigma=0.)
        hist.add(native, np.zeros(native.shape, dtype=bool))
        pixels += native.size
    q95, q99 = [pixel_quantile_from_histogram(hist.neg, hist.edges, pixel_fpr=r).value for r in (.05, .01)]
    if not np.isfinite([q95, q99]).all() or not q99 > q95 > 0:
        raise ValueError("normal tail requires finite q99 > q95 > 0; no epsilon fallback")
    return {"q95": q95, "q99": q99, "width": q99 - q95, "range": [lo, hi],
            "bins": 1 << 16, "native_pixels": pixels, "originals": len(records),
            "source_split": "validation", "image_fpr_claim": False}


def fusion(base, supplier, *, tail=None):
    """Historical formula is bit-preserving; tail replaces only its bonus mapping."""
    base, supplier = np.asarray(base), np.asarray(supplier)
    if base.dtype != np.float32 or supplier.dtype != np.float32 or base.shape != supplier.shape:
        raise ValueError("aligned float32 supplier/base maps required")
    if base.ndim != 2 or not base.size or not np.isfinite(base).all() or not np.isfinite(supplier).all():
        raise ValueError("invalid fusion input")
    if tail is None:
        mapped = supplier - 1
    else:
        q95, q99 = tail["q95"], tail["q99"]
        if not np.isfinite([q95, q99]).all() or not q99 > q95 > 0:
            raise ValueError("invalid locked tail statistics")
        mapped = (supplier - q95) / (q99 - q95)
    result = base + .1 * np.clip(mapped, 0, 3) * (base >= 1)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite fused map")
    return result


def factorial_gates(rows, cfg, *, normal_passed, replay_passed):
    """No best-arm selection: mining-tail must satisfy all three fixed contrasts."""
    if set(rows) != set(cfg["categories"]):
        raise ValueError("missing or unexpected category")
    for row in rows.values():
        if set(row["aupro_005"]) != set(ARMS):
            raise ValueError("all four supplier/mapping arms required")
        for values in row["aupro_005"].values():
            if set(values) != set(SUBSETS) or any(not np.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
                raise ValueError("finite all/regular/shift AU-PRO required")
    gates = {}
    for name, control in (("primary", "pca_current"), ("within_mining", "mining_current"), ("supplier_at_tail", "pca_tail")):
        pairs = {c: {"control": r["aupro_005"][control], "candidate": r["aupro_005"]["mining_tail"]} for c, r in rows.items()}
        gates[name] = decision({"replay_passed": bool(normal_passed and replay_passed), "categories": pairs},
                               {**cfg, "decision": cfg["decisions"][name]})
    interaction = {s: sum(r["aupro_005"]["mining_tail"][s] - r["aupro_005"]["mining_current"][s]
                          - r["aupro_005"]["pca_tail"][s] + r["aupro_005"]["pca_current"][s]
                          for r in rows.values()) / len(rows) for s in SUBSETS}
    return {"gates": gates, "factorial_interaction_macro": interaction,
            "passed": all(g["passes_fusion_pilot"] for g in gates.values())}
