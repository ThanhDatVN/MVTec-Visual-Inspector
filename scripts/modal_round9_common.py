"""Pinned R33 map cache, fixed48 roles and separate R34 sub-envelope payloads."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal_baseline as baseline
from modal_head_common import fingerprint, verified
from modal_round7_common import make_payload as reference_payload


def make_payload(names, phase):
    root = baseline.REPO / "reports/studies/modal"
    parent = root / "round8-reconstruction"
    old = json.loads((parent / "launch.json").read_text())
    sources = sorted(set(old["payload"]["sources"]) | set(names) |
                     {"modal_round9_common.py", "modal_layer_diagnostics.py", "modal_round9_score.py"})
    payload, rates, audit = reference_payload(sources)
    final = json.loads((parent / "final-billing-and-apps.json").read_text())
    assert final["root_call"]["status"] == "completed" and all(final["source_checks"].values())
    assert final["apps"] and all(int(a["tasks"]) == 0 for a in final["apps"])
    cfg = json.loads((baseline.REPO / "configs/experiments/modal/round9-layer-controls-v1.json").read_text())
    assert cfg["budget_usd"] == 5.4 and sum(cfg["subcaps_usd"].values()) == 5.4
    assert cfg["categories"] == payload["contract"]["categories"] and cfg["fit_originals"] == 48
    cfg = {**cfg, "total_envelope_usd": cfg["budget_usd"], "budget_usd": cfg["subcaps_usd"][phase], "phase": phase}
    assert audit["gross_before_usd"] + cfg["budget_usd"] + 2 <= 25
    assert all(payload[k] == old["payload"][k] for k in ("prepared", "manifests", "normal_ids", "normal_order", "public_order", "pca_directory", "pca_reference"))
    metadata = {c: {n: hashlib.sha256((parent / c / n).read_bytes()).hexdigest()
                    for n in ("normal.json", "inference.json")} for c in cfg["categories"]}
    payload.update(contract=cfg, fit_ids={c: old["payload"]["roles"][c]["fit"] for c in cfg["categories"]},
                   parent_r33={"directory": old["remote_directory"], "metadata_sha256": metadata,
                               "result_sha256": hashlib.sha256((parent / "result.json").read_bytes()).hexdigest(),
                               "metrics": json.loads((parent / "result.json").read_text())["categories"]})
    assert all(ids == payload["normal_ids"][c][:48] for c, ids in payload["fit_ids"].items())
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    audit.update(new_cap_usd=cfg["budget_usd"], total_r34_envelope_usd=5.4, phase=phase)
    return payload, rates, audit


def parent_records(cat, split, payload):
    from inspector.utils.hashing import hash_file

    root = Path("/results" + payload["parent_r33"]["directory"])
    if hash_file(root / "result.json") != payload["parent_r33"]["result_sha256"]:
        raise ValueError("R33 result changed")
    name = "normal.json" if split == "validation" else "inference.json"
    path = root / cat / name
    if hash_file(path) != payload["parent_r33"]["metadata_sha256"][cat][name]:
        raise ValueError("R33 metadata changed")
    return root, json.loads(path.read_text())


def parent_maps(root, row, names, scales=None):
    import numpy as np

    from inspector.utils.hashing import hash_file

    path = root / row["path"]
    if hash_file(path) != row["sha256"] or not verified(path, row["key"]):
        raise ValueError("R33 cached map changed")
    with np.load(path, allow_pickle=False) as z:
        maps = {n: z[n].copy() for n in names}
    if scales:
        maps = {n: a / scales[n] if n in scales else a for n, a in maps.items()}
    return maps
