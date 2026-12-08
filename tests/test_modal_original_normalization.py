from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("modal")
from modal_original_classic import normalized
from modal_round32_diagnostic import reconstruct


def test_original_raw_float16_roundtrip_and_supplier_normalization_match_reconstruction():
    rng = np.random.default_rng(27)
    raw = {name: rng.uniform(.1, 3, (7, 9)).astype(np.float32) for name in ("dino", "mask_cnn", "native_cnn")}
    index = {"smoothing_sigma": {"tiled_knn": 4., "patchcore": 4.}, "dino_p95": 1.3,
             "legacy_cnn_p95": 1.7, "native_cnn_p95": 1.5,
             "mask_policy": {"rule": {"closing_radius": 0, "erosion": 0, "fill": False, "mark": 0}, "threshold": 1.2}}
    size = (47, 31)
    image = np.zeros((31, 47, 3), np.uint8)
    values = {}
    for name, value in raw.items():
        model = SimpleNamespace(predict_raw=lambda _, value=value: SimpleNamespace(raw_map=value, input_size=size, native_size=size))
        values[name] = normalized(model, name, index, image)
        assert values[name].dtype == np.float32 and values[name].shape == (7, 11)
    expected, _ = reconstruct({n: a.astype(np.float16) for n, a in raw.items()},
                              {n: {"input": list(size), "native": list(size)} for n in raw}, index)
    assert np.array_equal(np.maximum(values["dino"], values["native_cnn"]), expected)
