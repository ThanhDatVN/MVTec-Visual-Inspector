"""Torch/Modal-free role and memory checks for native category extensions."""
from __future__ import annotations

import math
from pathlib import PurePosixPath


def normal_roles(ids, category):
    if len(ids) != 64 or len(set(ids)) != 64:
        raise ValueError("exact64 unique normal originals required")
    if any(PurePosixPath(i).parts[:3] != (category, "train", "good") or ".." in PurePosixPath(i).parts for i in ids):
        raise ValueError("training/good category originals only")
    return {"fit": ids[:48], "selection": ids[48:56], "audit": ids[56:]}


def cache_bytes(sizes, dimensions=4096):
    if not sizes or dimensions <= 0 or any(len(s) != 2 or any(not isinstance(v, int) or v <= 0 for v in s) for s in sizes):
        raise ValueError("positive native pixel dimensions required")
    return sum(math.ceil(w / 16) * math.ceil(h / 16) for w, h in sizes) * 2 * dimensions * 4


def fit_timeout(profile):
    """Conservative two-head bound from the measured, larger four-head workload."""
    times = [profile["cache"]["fill_seconds"], max(profile["four_head_step_seconds"]),
             profile["selection8_four_head_seconds"], max(profile["cache"]["teacher_seconds_including_RGB_verification"])]
    if not profile["passed"] or any(not math.isfinite(t) or t <= 0 for t in times):
        raise ValueError("passed finite full-cache measurements required")
    fill, step, select, teacher = times
    seconds = math.ceil((60 + 1.25 * (fill + 500 * step + 7 * select + 8 * teacher)) / 60) * 60
    if seconds > 420:
        raise ValueError("measured training bound exceeds the prospective420s slot")
    return seconds
