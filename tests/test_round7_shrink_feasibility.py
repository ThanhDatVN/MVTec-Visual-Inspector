"""Check the scalar feasibility reduction against explicit orthogonal projection."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "shrink", Path(__file__).resolve().parents[1] / "scripts/analyze_round7_shrink.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_energy_identity_and_gate_feasibility():
    # Independent 2D geometry: U=e1 and unit changes with given projected energy.
    illumination = np.array([np.sqrt(0.6), np.sqrt(0.4)])
    local = np.array([np.sqrt(0.2), np.sqrt(0.8)])
    for a in (0, 0.1, 0.5, 1):
        operator = np.diag([1 - a, 1])
        for change, retained in ((illumination, 0.4), (local, 0.8)):
            actual = np.square(operator @ change).sum()
            predicted = 1 - (2 * a - a * a) * (1 - retained)
            np.testing.assert_allclose(actual, predicted, rtol=0, atol=1e-14)
    assert MODULE.feasible_shrink(0.4, 0.8)["jointly_feasible"]
    assert not MODULE.feasible_shrink(0.4, 0.36)["jointly_feasible"]
