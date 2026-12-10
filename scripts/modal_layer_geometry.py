"""GT-only background exposure denominators for descriptive FP distance attribution."""

from __future__ import annotations


def geometry_exposure(cat, payload):
    from pathlib import Path

    import cv2
    import numpy as np
    from PIL import Image

    from inspector.utils.hashing import hash_file

    rows = {n: {"images": 0, "gt_pixels": 0, "background_pixels": 0,
                "background_distance_bands_le4_le16_le64_over64": [0, 0, 0, 0]}
            for n in ("regular", "shift", "all")}
    entries = {r["id"]: r for r in payload["manifests"][cat]["entries"]}
    for identity in payload["public_order"][cat]:
        row = entries[identity]
        if not row["label"]:
            continue
        path = Path(payload["data_root"]) / cat / "data" / row["mask"]
        if hash_file(path) != row["mask_sha256"]:
            raise ValueError("geometry GT changed")
        with Image.open(path) as image:
            gt = np.asarray(image.convert("L")) > 0
        if not gt.any():
            raise ValueError("geometry GT empty")
        distance = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        bins = np.bincount(np.searchsorted([4, 16, 64], distance[~gt], side="left"), minlength=4)
        for subset in ("all", "regular" if identity.endswith("_regular.png") else "shift"):
            out = rows[subset]
            out["images"] += 1
            out["gt_pixels"] += int(gt.sum())
            out["background_pixels"] += int((~gt).sum())
            for i, value in enumerate(bins):
                out["background_distance_bands_le4_le16_le64_over64"][i] += int(value)
    return {"groups": rows,
            "scope": "Post-hoc descriptive GT geometry denominators; prevents interpreting FP mass as spatial preference without exposure. No model, metric, threshold or decision change"}
