"""Head-feature caches must survive relocation and reject stale or corrupt results."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from inspector.utils.hashing import hash_file

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ad2_e23_head_features.py"
SPEC = importlib.util.spec_from_file_location("head_features_cache", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_incompatible_and_corrupt_caches_never_resume(tmp_path):
    done = tmp_path / "done.json"
    assert not module.verified_feature_cache(done, "key-a")
    feature = tmp_path / "feature.npz"
    feature.write_bytes(b"fake feature content")
    done.write_text(json.dumps({"cache_key": "key-a", "files": {feature.name: hash_file(feature)}}))
    assert module.verified_feature_cache(done, "key-a")
    with pytest.raises(ValueError, match="incompatible"):
        module.verified_feature_cache(done, "key-b")
    feature.write_bytes(b"changed")
    with pytest.raises(ValueError, match="corrupt"):
        module.verified_feature_cache(done, "key-a")
    feature.unlink()
    with pytest.raises(ValueError, match="incomplete"):
        module.verified_feature_cache(done, "key-a")


def test_legacy_completion_marker_requires_a_new_output_directory(tmp_path):
    done = tmp_path / "done.json"
    done.write_text(json.dumps({"category": "vial", "variants": 3}))
    with pytest.raises(ValueError, match="incompatible"):
        module.verified_feature_cache(done, "key-a")


def test_legacy_synthetic_seeds_reproduce_original_all_category_run():
    for i, cat in enumerate(module.CATEGORIES):
        want = np.random.default_rng((0, i, 3, 2)).random(16)
        got = module.feature_rng(0, cat, "unused-legacy-id", 3, 2, "legacy-v1").random(16)
        np.testing.assert_array_equal(got, want)
