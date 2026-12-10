"""Aggregate public defect scale and fixed-recipe support; never tune or open private data."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from server_selected_recipe import array, pack, selected

from inspector.models.base import postprocess_map
from inspector.utils.hashing import hash_file

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def main():
    cv2.setNumThreads(4)
    proof = STUDIES / "full-deployment-public-quality.json"
    quality = json.loads(proof.read_text())
    assert quality["passed"]
    parts = {f: pack(ROOT / f"artifacts/modal/output-packs/round44-{f}-public-pack/extracted") for f in ("base", "pca", "hm")}
    for field, (root, _, _) in parts.items():
        assert hash_file(root / "index.json") == quality["archives"][field]["index_sha256"]
    manifests = json.loads((STUDIES / "round3-eight/launch.json").read_text())["payload"]["manifests"]
    results = {}
    for cat in quality["categories"]:
        entries = {r["id"]: r for r in manifests[cat]["entries"] if r["split"] == "test_public"}
        lookups = {f: {r["id"]: r for r in records[cat]} for f, (_, _, records) in parts.items()}
        assert all(set(v) == set(entries) for v in lookups.values())
        tail_path = STUDIES / "round23-head-pack/staging" / cat / "index.json"
        assert hash_file(tail_path) == quality["normal_tail_sha256"][cat]
        tail = json.loads(tail_path.read_text())["tail"]
        groups = {s: {"areas": [], "narrow": [], "base_support": [], "boosted_support": [],
                      "images": 0, "anomalous_images": 0, "truth_pixels": 0, "boosted_truth_pixels": 0,
                      "background_pixels": 0, "boosted_background_pixels": 0}
                  for s in ("all", "regular", "shift")}
        for ident, entry in entries.items():
            assert Path(ident).parts[:2] == (cat, "test_public")
            row = lookups["base"][ident]
            size = tuple(row["native"])
            truth = np.zeros((size[1], size[0]), np.uint8)
            if entry["mask"]:
                path = ROOT / "data/raw/mvtec_ad2" / entry["mask"]
                assert hash_file(path) == entry["mask_sha256"]
                with Image.open(path) as image:
                    truth = (np.asarray(image.convert("L")) > 0).astype(np.uint8)
            assert bool(truth.any()) == bool(entry["label"])
            values = [array(parts[f][0], lookups[f][ident], f) for f in ("base", "pca", "hm")]
            base = postprocess_map(values[0], input_size=size, native_size=size, sigma=0.)
            score = postprocess_map(selected(*values, tail), input_size=size, native_size=size, sigma=0.)
            boosted = score > base
            regions, labels, stats, _ = cv2.connectedComponentsWithStats(truth, connectivity=8)
            area = stats[1:, cv2.CC_STAT_AREA]
            narrow = np.minimum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT])
            counts = np.bincount(labels.ravel(), weights=(base >= 1).ravel(), minlength=regions)[1:]
            changes = np.bincount(labels.ravel(), weights=boosted.ravel(), minlength=regions)[1:]
            positive = truth.astype(bool)
            for subset in ("all", "regular" if ident.endswith("_regular.png") else "shift"):
                group = groups[subset]
                group["areas"].extend(area.tolist())
                group["narrow"].extend(narrow.tolist())
                group["base_support"].extend((counts / area).tolist())
                group["boosted_support"].extend((changes / area).tolist())
                group["images"] += 1
                group["anomalous_images"] += int(bool(entry["label"]))
                group["truth_pixels"] += int(positive.sum())
                group["boosted_truth_pixels"] += int((boosted & positive).sum())
                group["background_pixels"] += int((~positive).sum())
                group["boosted_background_pixels"] += int((boosted & ~positive).sum())
        summary = {}
        for subset, group in groups.items():
            areas = np.asarray(group.pop("areas"))
            narrow = np.asarray(group.pop("narrow"))
            support = np.asarray(group.pop("base_support"))
            boost = np.asarray(group.pop("boosted_support"))
            assert len(areas) > 0
            summary[subset] = {**group, "regions": len(areas),
                               "area_pixels_q10_q50_q90": np.quantile(areas, [.1, .5, .9]).tolist(),
                               "regions_area_le_16x16": int(np.sum(areas <= 256)),
                               "regions_bbox_short_side_le_16": int(np.sum(narrow <= 16)),
                               "region_mean_fraction_base_ge_1": float(np.mean(support)),
                               "regions_base_ge_1_zero_support": int(np.sum(support == 0)),
                               "region_mean_fraction_score_increased": float(np.mean(boost)),
                               "regions_score_increased_zero_support": int(np.sum(boost == 0))}
        results[cat] = summary
        print(json.dumps({"category": cat, **summary["all"]}), flush=True)
    report = {"public_quality_sha256": hash_file(proof), "source_sha256": hash_file(__file__),
              "categories": results, "connectivity": 8, "native_patch_side_reference": 16,
              "private_images_opened": 0, "model_or_threshold_changed": False,
              "scope": "Post-hoc reused-public diagnostic only. Patch-size comparisons are geometric, not proof of feature blindness. Score increase/support is not recall or AU-PRO. No new selection or private eligibility."}
    path = STUDIES / "public-region-diagnostics.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
