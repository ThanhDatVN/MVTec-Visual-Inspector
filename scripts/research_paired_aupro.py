"""Paired public scoring: shared GT regions and negative draws, exact F32 score storage."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from inspector.metrics.aupro import PROAccumulator


class PairedPRO:
    """Use the frozen accumulator's curves with identical sampled pixels for every arm.

    All maps must already be finite native float32. F16 artifacts are represented
    exactly as float32. Storing those values as F32 loses no information relative
    to PROAccumulator's F64 conversion; quantile/curve arithmetic remains unchanged.
    Region arrays are shared by the all/subset collectors, avoiding duplicate labels.
    """

    def __init__(self, names, records):
        self.names = tuple(names)
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("unique score names required")
        self.rate = min(1., 2_000_000 / sum(r["native"][0] * r["native"][1] for r in records))
        self.acc = {n: {s: PROAccumulator(negative_rate=self.rate, seed=0) for s in ("all", "regular", "shift")} for n in self.names}
        self.counts = dict.fromkeys(("all", "regular", "shift"), 0)
        self.pending = None

    def prepare(self, truth, regular):
        if self.pending is not None:
            raise ValueError("finish all named maps before another image")
        truth = np.asarray(truth, dtype=bool)
        labelled, count = ndimage.label(truth, structure=np.ones((3, 3), int))
        # Full flat indexing preserves connected-component order and pixel identity.
        regions = []
        width = truth.shape[1]
        for component, slices in enumerate(ndimage.find_objects(labelled), 1):
            if slices is None:
                continue
            yy, xx = np.where(labelled[slices] == component)
            regions.append((yy + slices[0].start) * width + xx + slices[1].start)
        assert len(regions) == count
        negatives = np.flatnonzero(~truth.ravel())
        subsets = ("all", "regular" if regular else "shift")
        draws = {}
        for subset in subsets:
            if self.rate < 1 and len(negatives):
                keep = np.random.default_rng([0, self.counts[subset]]).random(len(negatives)) < self.rate
                draws[subset] = negatives[keep]
            else:
                draws[subset] = negatives
            self.counts[subset] += 1
        self.pending = {"shape": truth.shape, "regions": regions, "draws": draws,
                        "negatives_seen": len(negatives), "remaining": set(self.names)}

    def add(self, name, score):
        pending = self.pending
        if pending is None or name not in pending["remaining"]:
            raise ValueError("unexpected or repeated arm for this image")
        score = np.asarray(score)
        if score.dtype != np.float32 or score.shape != pending["shape"] or not np.isfinite(score).all():
            raise ValueError("finite aligned native F32 score required")
        flat = score.ravel()
        regions = [np.sort(flat[index]) for index in pending["regions"]]
        for subset, indices in pending["draws"].items():
            acc = self.acc[name][subset]
            acc.regions.extend(regions)
            acc._negatives.append(flat[indices].copy())
            acc.n_negatives_seen += pending["negatives_seen"]
            acc._count += 1
        pending["remaining"].remove(name)
        if not pending["remaining"]:
            self.pending = None

    def finish(self):
        if self.pending is not None:
            raise ValueError("incomplete paired image")
        return {n: {s: a.curves((.05,), num_thresholds=512, negatives=a.negatives().astype(np.float64))[.05].au_pro
                    for s, a in subsets.items()} for n, subsets in self.acc.items()}
