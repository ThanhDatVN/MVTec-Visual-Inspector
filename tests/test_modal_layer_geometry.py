from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image

SPEC = importlib.util.spec_from_file_location(
    "geometry", Path(__file__).resolve().parents[1] / "scripts/modal_layer_geometry.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_background_band_exposure_against_integer_euclidean_geometry(tmp_path):
    truth = np.zeros((2, 100), np.uint8)
    truth[0, 0] = 255
    relative = "toy/test_public/ground_truth/bad/000_mask.png"
    path = tmp_path / "toy/data" / relative
    path.parent.mkdir(parents=True)
    Image.fromarray(truth).save(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    identities = ["toy/test_public/bad/000_regular.png", "toy/test_public/bad/000_shift_1.png"]
    entries = [{"id": n, "label": 1, "mask": relative, "mask_sha256": digest} for n in identities]
    normal = "toy/test_public/good/000_regular.png"
    entries.append({"id": normal, "label": 0, "mask": None})
    payload = {"data_root": str(tmp_path), "public_order": {"toy": [*identities, normal]},
               "manifests": {"toy": {"entries": entries}}}
    result = MODULE.geometry_exposure("toy", payload)["groups"]
    expected = [0, 0, 0, 0]
    for y in range(2):
        for x in range(100):
            if x == y == 0:
                continue
            squared = x * x + y * y
            band = 0 if squared <= 16 else 1 if squared <= 256 else 2 if squared <= 4096 else 3
            expected[band] += 1
    for subset in ("regular", "shift"):
        assert result[subset]["images"] == 1
        assert result[subset]["gt_pixels"] == 1
        assert result[subset]["background_pixels"] == 199
        assert result[subset]["background_distance_bands_le4_le16_le64_over64"] == expected
    assert result["all"]["background_distance_bands_le4_le16_le64_over64"] == [2 * v for v in expected]
    assert result["all"]["images"] == 2
