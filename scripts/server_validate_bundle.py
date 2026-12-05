"""Stricter native/finite/checksum preflight before the unmodified MVTec checker."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from inspector.utils.hashing import hash_file

CATEGORIES = ("can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts")
COUNTS = (321, 314, 255, 277, 142, 276, 232, 228)
SPLITS = ("test_private", "test_private_mixed")


def finite_float16(value):
    value = np.asarray(value)
    if value.ndim != 2 or not value.size or not np.isfinite(value).all():
        raise ValueError("finite single-channel anomaly map required")
    if np.max(np.abs(value)) > np.finfo(np.float16).max:
        raise ValueError("anomaly score would overflow float16")
    return value.astype(np.float16)


def input_manifest(data_root):
    rows = []
    for cat, count in zip(CATEGORIES, COUNTS):
        for split in SPLITS:
            paths = sorted((Path(data_root) / cat / split).rglob("*.png"))
            if len(paths) != count or len({p.stem for p in paths}) != count:
                raise ValueError("private input count/identity mismatch: " + cat + "/" + split)
            for path in paths:
                with Image.open(path) as im:
                    native = list(im.size)
                rows.append({"id": path.relative_to(data_root).as_posix(), "category": cat, "split": split,
                             "stem": path.stem, "native": native, "input_sha256": hash_file(path)})
    return rows


def validate(root, records):
    import tifffile

    root = Path(root)
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("unique complete input manifest required")
    expected = {}
    for r in records:
        for directory, suffix in (("anomaly_images", ".tiff"), ("anomaly_images_thresholded", ".png")):
            rel = Path(directory) / r["category"] / r["split"] / (r["stem"] + suffix)
            if any(part in ("..", "") for part in rel.parts) or rel.is_absolute():
                raise ValueError("unsafe output path")
            if rel.as_posix() in expected:
                raise ValueError("duplicate output identity")
            expected[rel.as_posix()] = r
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != set(expected):
        raise ValueError(f"submission file set differs: missing={len(set(expected) - actual)}, extra={len(actual - set(expected))}")
    hashes, mask_nonempty = {}, 0
    for rel, r in expected.items():
        path = root / rel
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("submission link/path escapes output root")
        if rel.startswith("anomaly_images/"):
            value = tifffile.imread(path)
            if value.dtype != np.float16 or value.ndim != 2 or not np.isfinite(value).all():
                raise ValueError("map must be finite single-channel float16 TIFF")
        else:
            with Image.open(path) as im:
                value = np.asarray(im)
            if value.dtype != np.uint8 or value.ndim != 2 or not np.isin(value, (0, 255)).all():
                raise ValueError("mask must be single-channel uint8 PNG in {0,255}")
            mask_nonempty += int(value.any())
        if value.shape != (r["native"][1], r["native"][0]):
            raise ValueError("output does not have input native geometry")
        hashes[rel] = hash_file(path)
    return {"passed": True, "images": len(records), "files": len(hashes), "sha256": hashes,
            "nonempty_masks": mask_nonempty, "finite_native_readback": True,
            "scope": "Structural/numeric validation only; no private quality metric or label inference"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.submission, input_manifest(args.data_root))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "sha256"}))
