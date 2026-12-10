"""Freeze grouped development folds and audit the stored registry before Modal runs."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from inspector.data import load_category
from inspector.data.synthetic_defects import synthetic_rng
from inspector.utils.hashing import hash_object

CATEGORIES = ("can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts")


def main() -> None:
    root = Path("data/raw/mvtec_ad2")
    output = Path("reports/studies/modal")
    output.mkdir(parents=True, exist_ok=True)
    categories = {}
    for cat in CATEGORIES:
        idx = load_category(root, cat, layout="mvtec_ad2")
        objects = defaultdict(list)
        for sample in idx["test_public"]:
            match = re.fullmatch(r"(\d+)_(.+)", sample.image_path.stem)
            if not match:
                raise ValueError(f"unrecognized capture ID in {cat}")
            objects[f"{sample.label}:{match.group(1)}"].append(sample.rel_id(root))
        folds = {}
        for label in (0, 1):
            keys = sorted(k for k in objects if k.startswith(f"{label}:"))
            rng = synthetic_rng(0, cat, "outer-fold", label, version="modal-protocol-1")
            keys = [keys[i] for i in rng.permutation(len(keys))]
            folds.update({key: i % 3 for i, key in enumerate(keys)})
        head_folds = {}
        training = sorted(s.rel_id(root) for s in idx["train"])
        rng = synthetic_rng(0, cat, "head-fold", 0, version="modal-protocol-1")
        for i, j in enumerate(rng.permutation(len(training))):
            head_folds[training[j]] = i % 2
        categories[cat] = {
            "test_objects": [{"id": k, "fold": folds[k], "images": sorted(objects[k])} for k in sorted(objects)],
            "train_head_folds": head_folds,
            "content_manifests": {s: idx[s].manifest()["manifest_sha256"]
                                  for s in ("train", "validation", "test_public")},
        }
        print(f"{cat}: {len(objects)} objects, {len(training)} training images", flush=True)
    body = {"version": 1, "role": "development_already_used", "seed": 0,
            "categories": categories, "new_confirmation_test_read": False}
    record = {**body, "manifest_hash": hash_object(body)}
    (output / "object-folds.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("Protocol manifest:", record["manifest_hash"])


if __name__ == "__main__":
    main()
