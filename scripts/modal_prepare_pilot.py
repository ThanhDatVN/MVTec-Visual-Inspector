"""Build a hash-pinned, small AD2 bundle for M01. No private images or credentials."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from inspector.config import load_config
from inspector.data import load_category
from inspector.data.synthetic_defects import synthetic_rng
from inspector.utils.hashing import hash_file, hash_object


def main() -> None:
    root = Path("data/raw/mvtec_ad2")
    out = Path("artifacts/modal")
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/experiments/modal/pilot-v1.yaml")
    selected = {}
    for cat in cfg["categories"]:
        idx = load_category(root, cat, layout="mvtec_ad2")
        selected[cat] = {}
        for split, label, count in (("train", 0, cfg["train_normals"]),
                                    ("validation", 0, cfg["validation_normals"]),
                                    ("test_public", 0, cfg["test_normals"]),
                                    ("test_public", 1, cfg["test_anomalous"])):
            samples = list(idx[split].filter(label=label))
            rng = synthetic_rng(cfg["seed"], cat, split, label, version="pilot-selection-1")
            pick = sorted(rng.choice(len(samples), min(count, len(samples)), replace=False))
            records = selected[cat].setdefault(split, [])
            for i in pick:
                sample = samples[i]
                records.append({"id": sample.rel_id(root), "label": sample.label,
                                "sha256": hash_file(sample.image_path),
                                "mask": sample.mask_path.relative_to(root).as_posix() if sample.mask_path else None,
                                "mask_sha256": hash_file(sample.mask_path) if sample.mask_path else None})
    body = {"config": cfg, "selected": selected}
    manifest = {**body, "selection_hash": hash_object(body)}
    selection = out / "pilot-selection.json"
    selection.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    archive = out / "pilot-data.tar"
    with tarfile.open(archive, "w") as tar:
        paths = {entry[field] for splits in selected.values() for entries in splits.values()
                 for entry in entries for field in ("id", "mask") if entry[field]}
        for rel in sorted(paths):
            tar.add(root / rel, arcname=f"data/{rel}", recursive=False)
        tar.add(selection, arcname="selection.json")
    summary = {"selection_hash": manifest["selection_hash"], "archive_sha256": hash_file(archive),
               "archive_bytes": archive.stat().st_size,
               "counts": {c: {s: len(e) for s, e in splits.items()} for c, splits in selected.items()}}
    report = Path("reports/studies/modal")
    report.mkdir(parents=True, exist_ok=True)
    (report / "pilot-selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
