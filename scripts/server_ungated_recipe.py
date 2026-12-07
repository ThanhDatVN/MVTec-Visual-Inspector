"""Globally fixed R61 winner; identical function used by the public evaluation."""
from __future__ import annotations

from research_support_gates import compose

RECIPE = {"operation": "sum", "tail_clip": 10, "support_gate": "none"}


def selected(base, pca, hm, tail):
    return compose(base, pca, hm, tail, "ungated")
