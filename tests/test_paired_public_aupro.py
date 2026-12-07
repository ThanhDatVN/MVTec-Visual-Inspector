"""Independent original collector parity under capture subsets, sampling and ties."""
import sys
from pathlib import Path

import numpy as np
import pytest

from inspector.metrics.aupro import PROAccumulator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from research_paired_aupro import PairedPRO


def test_paired_collector_exactly_replays_original_with_sampled_negatives():
    rng = np.random.default_rng(53)
    records = [{"native": [1200, 900]} for _ in range(6)]
    paired = PairedPRO(("f32", "f16"), records)
    original = {n: {s: PROAccumulator(negative_rate=paired.rate, seed=0) for s in ("all", "regular", "shift")} for n in paired.names}
    for i in range(6):
        truth = np.zeros((90, 120), bool)
        if i != 4:
            truth[7:9, 11:13] = True
            truth[9, 13] = True  # diagonal connection must stay the same component
            truth[40:80, 70:100] = True
        value = (rng.normal(size=truth.shape)*.03 + truth*.1 + 10).astype(np.float32)
        maps = {"f32": value, "f16": value.astype(np.float16).astype(np.float32)}
        regular = i % 3 == 0
        paired.prepare(truth, regular)
        for name, score in maps.items():
            paired.add(name, score)
            for subset in ("all", "regular" if regular else "shift"):
                original[name][subset].add(score, truth)
    expected = {n: {s: a.curves((.05,), num_thresholds=512)[.05].au_pro for s, a in subsets.items()} for n, subsets in original.items()}
    actual = paired.finish()
    for name in paired.names:
        for subset in expected[name]:
            assert actual[name][subset] == pytest.approx(expected[name][subset], abs=1e-12)
            old, new = original[name][subset], paired.acc[name][subset]
            np.testing.assert_array_equal(old.negatives(), new.negatives())
            assert len(old.regions) == len(new.regions)
            for a, b in zip(old.regions, new.regions):
                np.testing.assert_array_equal(a, b)


def test_missing_or_duplicate_arm_cannot_produce_a_result():
    paired = PairedPRO(("a", "b"), [{"native": [10, 10]}])
    truth = np.zeros((10, 10), bool)
    paired.prepare(truth, True)
    paired.add("a", np.ones((10, 10), np.float32))
    with pytest.raises(ValueError):
        paired.add("a", np.ones((10, 10), np.float32))
    with pytest.raises(ValueError):
        paired.finish()
    with pytest.raises(ValueError):
        paired.prepare(truth, False)
