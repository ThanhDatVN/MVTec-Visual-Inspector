"""The fixed global seed0 sum10 recipe, shared by public proof and final export."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from inspector.utils.hashing import hash_file


def selected(base, pca, hm, tail):
    values = [np.asarray(a) for a in (base, pca, hm)]
    if any(a.dtype != np.float32 or a.ndim != 2 or not a.size or not np.isfinite(a).all() for a in values):
        raise ValueError("finite aligned float32 component maps required")
    if len({a.shape for a in values}) != 1 or not 0 < tail["q95"] < tail["q99"] or tail["width"] <= 0:
        raise ValueError("aligned components and locked normal tail required")
    cp = np.clip(pca - 1, 0, 3)
    ht = np.clip((hm - tail["q95"]) / tail["width"], 0, 10)
    return base + .1 * (cp + ht) * (base >= 1)


def pack(root):
    root = Path(root)
    index = json.loads((root / "index.json").read_text())
    records = {}
    for c, item in index["categories"].items():
        assert hash_file(root / item["path"]) == item["sha256"]
        category = json.loads((root / item["path"]).read_text())
        row = category["records_file"]
        assert hash_file(root / row["path"]) == row["sha256"]
        doc = json.loads((root / row["path"]).read_text())
        assert doc["model_identity"] == index["model_identity"] and doc["field"] == index["field"]
        records[c] = doc["records"]
    assert sum(len(a) for a in records.values()) == index["images"]
    return root, index, records


def array(root, row, field):
    path = Path(root) / row["path"]
    assert hash_file(path) == row["sha256"]
    with np.load(path, allow_pickle=False) as z:
        value = z[field].copy()
    if value.dtype != np.float32 or value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError("invalid packed normalized component")
    return value
