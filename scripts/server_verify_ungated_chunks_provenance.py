"""Bind native render receipts to the frozen inputs, code and validated archive members."""
from __future__ import annotations

from pathlib import PurePosixPath

from inspector.utils.hashing import hash_object


def verify(doc, records, *, archives, quality_sha256, manifest_sha256, renderer_sha256, legacy_renderer_sha256, members):
    expected_environment = {"opencv": "5.0.0", "numpy": "2.4.6", "tifffile": "2026.3.3"}
    assert doc["environment"] == expected_environment
    assert doc["passed"] and doc["images"] == len(records) and doc["files"] == 2 * len(records)
    assert doc["deployment_seed"] == 0 and doc["selected_recipe"] == {"operation": "sum", "tail_clip": 10, "support_gate": "none"}
    assert doc["private_gt_opened"] == 0 and not doc["private_quality_evaluated"] and not doc["web_submitted"]
    assert doc["public_quality_sha256"] == quality_sha256 and doc["private_archives"] == archives
    identity = hash_object({"private_archives": archives, "quality_sha256": quality_sha256,
                            "input_manifest_sha256": manifest_sha256, "renderer_sha256": renderer_sha256,
                            "environment": expected_environment})
    assert doc["identity"] == identity
    legacy_identity = hash_object({"private_archives": archives, "quality_sha256": quality_sha256,
                                   "input_manifest_sha256": manifest_sha256, "renderer_sha256": legacy_renderer_sha256,
                                   "environment": expected_environment})
    assert doc["legacy_renderer_sha256"] == legacy_renderer_sha256 and doc["legacy_render_identity"] == legacy_identity
    expected = {r["id"]: r for r in records}
    rendered = {r["id"]: r for r in doc["records"]}
    assert len(expected) == len(records) == len(doc["records"]) and set(expected) == set(rendered)
    bound = {}
    for ident, row in expected.items():
        saved = rendered[ident]
        assert saved["identity"] == identity and saved["input_sha256"] == row["input_sha256"]
        if "reused_from_identity" in saved:
            assert saved["reused_from_identity"] == legacy_identity
        for key, folder, suffix in (("map", "anomaly_images", ".tiff"), ("mask", "anomaly_images_thresholded", ".png")):
            relative = str(PurePosixPath(folder) / row["category"] / row["split"] / (row["stem"] + suffix))
            assert saved[key] == relative and relative not in bound
            assert saved[key + "_sha256"] == members[relative]
            bound[relative] = saved[key + "_sha256"]
    assert bound == members
    return {"passed": True, "identity": identity, "images": len(records), "files": len(bound),
            "input_code_and_archive_members_bound": True}
