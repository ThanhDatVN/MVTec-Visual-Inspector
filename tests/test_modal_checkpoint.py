"""A checkpoint must keep numeric arrays exact and reject corrupt or unrelated banks."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "modal_bank_checkpoint.py"
SPEC = importlib.util.spec_from_file_location("modal_bank_checkpoint", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
checkpoint = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checkpoint)


class FakeBank:
    def state_dict(self):
        return {"hparams": {"layers": [7]}, "transform": {"normalize": "imagenet"}, "stats": {},
                "banks": [np.arange(24, dtype=np.float16).reshape(6, 4)],
                "means": [np.ones(4, dtype=np.float16)], "norms": [np.arange(6, dtype=np.float32)]}

    def load_state_dict(self, state):
        self.loaded = state
        return self


def test_checkpoint_round_trip_and_provenance(tmp_path):
    before, after = FakeBank(), FakeBank()
    checkpoint.save_fitted_bank(before, tmp_path, provenance={"fit_manifest": "train-a", "seed": 0})
    checkpoint.restore_fitted_bank(after, tmp_path, expected_provenance={"fit_manifest": "train-a", "seed": 0})
    for kind in ("banks", "means", "norms"):
        np.testing.assert_array_equal(after.loaded[kind][0], before.state_dict()[kind][0])
    with pytest.raises(ValueError, match="provenance"):
        checkpoint.restore_fitted_bank(after, tmp_path, expected_provenance={"fit_manifest": "train-b"})


def test_tampered_checkpoint_never_reaches_model_loader(tmp_path):
    checkpoint.save_fitted_bank(FakeBank(), tmp_path, provenance={"seed": 0})
    (tmp_path / "bank.npz").write_bytes(b"corrupt payload")
    model = FakeBank()
    with pytest.raises(ValueError, match="checksum"):
        checkpoint.restore_fitted_bank(model, tmp_path, expected_provenance={"seed": 0})
    assert not hasattr(model, "loaded")
