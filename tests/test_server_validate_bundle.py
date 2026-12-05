"""A submission needs both exact file identities and native finite readback."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from server_validate_bundle import finite_float16, validate


def bundle(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    row = {"id": "can/test_private/000_regular.png", "category": "can", "split": "test_private", "stem": "000_regular", "native": [13, 7]}
    m = tmp_path / "anomaly_images/can/test_private/000_regular.tiff"
    b = tmp_path / "anomaly_images_thresholded/can/test_private/000_regular.png"
    m.parent.mkdir(parents=True)
    b.parent.mkdir(parents=True)
    tifffile.imwrite(m, np.zeros((7, 13), dtype=np.float16))
    Image.fromarray(np.zeros((7, 13), dtype=np.uint8)).save(b)
    return row, m, b


def test_valid_roundtrip_has_exact_checksums_and_empty_mask_is_valid(tmp_path):
    row, _, _ = bundle(tmp_path)
    got = validate(tmp_path, [row])
    assert got["passed"] and got["files"] == 2 and got["nonempty_masks"] == 0


def test_missing_mask_is_not_a_submission_ready_bundle(tmp_path):
    row, _, mask = bundle(tmp_path)
    mask.unlink()
    with pytest.raises(ValueError, match="missing=1"):
        validate(tmp_path, [row])


def test_nonfinite_map_is_rejected_even_if_official_dtype_check_would_pass(tmp_path):
    tifffile = pytest.importorskip("tifffile")

    row, path, _ = bundle(tmp_path)
    tifffile.imwrite(path, np.full((7, 13), np.inf, dtype=np.float16))
    with pytest.raises(ValueError, match="finite"):
        validate(tmp_path, [row])


def test_wrong_native_geometry_and_nonbinary_mask_are_rejected(tmp_path):
    row, _, mask = bundle(tmp_path)
    Image.fromarray(np.ones((7, 13), dtype=np.uint8)).save(mask)
    with pytest.raises(ValueError, match="mask"):
        validate(tmp_path, [row])
    Image.fromarray(np.zeros((7, 12), dtype=np.uint8)).save(mask)
    with pytest.raises(ValueError, match="geometry"):
        validate(tmp_path, [row])


@pytest.mark.parametrize("value", [np.array([[np.nan]]), np.array([[np.inf]]), np.array([[65505.]])])
def test_export_never_silently_quantizes_overflow_or_nonfinite_scores(value):
    with pytest.raises(ValueError):
        finite_float16(value)
