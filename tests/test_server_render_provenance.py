import copy

import pytest
from server_verify_render_provenance import verify

from inspector.utils.hashing import hash_object


def fixture():
    records = [{"id": "can/test_private/000_regular.png", "category": "can", "split": "test_private",
                "stem": "000_regular", "input_sha256": "input"}]
    environment = {"opencv": "5.0.0", "numpy": "2.4.6", "tifffile": "2026.3.3"}
    identity = hash_object({"private_archives": {"base": {"sha256": "base"}}, "quality_sha256": "quality",
                            "input_manifest_sha256": "manifest", "renderer_sha256": "renderer", "environment": environment})
    row = {"id": records[0]["id"], "input_sha256": "input", "identity": identity,
           "map": "anomaly_images/can/test_private/000_regular.tiff", "map_sha256": "map",
           "mask": "anomaly_images_thresholded/can/test_private/000_regular.png", "mask_sha256": "mask"}
    doc = {"passed": True, "identity": identity, "environment": environment, "images": 1, "files": 2,
           "deployment_seed": 0, "selected_recipe": {"operation": "sum", "tail_clip": 10}, "private_gt_opened": 0,
           "private_quality_evaluated": False, "web_submitted": False, "public_quality_sha256": "quality",
           "private_archives": {"base": {"sha256": "base"}}, "records": [row]}
    args = {"archives": copy.deepcopy(doc["private_archives"]), "quality_sha256": "quality", "manifest_sha256": "manifest",
            "renderer_sha256": "renderer", "members": {row["map"]: "map", row["mask"]: "mask"}}
    return doc, records, args


def test_provenance_binds_both_files_to_original_input_and_frozen_code():
    doc, records, args = fixture()
    assert verify(doc, records, **args)["input_code_and_archive_members_bound"]


@pytest.mark.parametrize("key,value", [("input_sha256", "wrong-input"), ("mask_sha256", "wrong-mask"), ("map", "../other.tiff")])
def test_mutated_input_mask_or_path_is_rejected(key, value):
    doc, records, args = fixture()
    doc["records"][0][key] = value
    with pytest.raises(AssertionError):
        verify(doc, records, **args)


def test_wrong_renderer_or_duplicate_image_cannot_claim_readiness():
    doc, records, args = fixture()
    with pytest.raises(AssertionError):
        verify(doc, records, **{**args, "renderer_sha256": "changed"})
    doc["records"].append(copy.deepcopy(doc["records"][0]))
    with pytest.raises(AssertionError):
        verify(doc, records, **args)
