"""Native padding and image role boundaries must survive category extension."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from modal_extension_protocol import cache_bytes, fit_timeout, normal_roles


def ids():
    return [f"can/train/good/{i:03d}_regular.png" for i in range(64)]


def test_roles_preserve_fixed_original_order_and_exclude_audit_from_cache():
    source = ids()
    roles = normal_roles(source, "can")
    assert roles["fit"] == source[:48] and roles["selection"] == source[48:56]
    assert roles["audit"] == source[56:]
    assert not set(roles["fit"] + roles["selection"]) & set(roles["audit"])


@pytest.mark.parametrize("value", [ids()[:63], ids()[:63] + ids()[:1],
    [*ids()[:63], "can/validation/good/000.png"], [*ids()[:63], "vial/train/good/000.png"],
    [*ids()[:63], "can/train/good/../bad.png"]])
def test_wrong_counts_self_match_or_validation_roles_are_rejected(value):
    with pytest.raises(ValueError):
        normal_roles(value, "can")


def test_cache_bound_pads_both_axes_and_stores_two_f32_groups():
    assert cache_bytes([(17, 33)], dimensions=8) == 2 * 3 * 2 * 8 * 4
    assert cache_bytes([(2448, 2048)] * 56) / 2**30 == 33.46875


@pytest.mark.parametrize("sizes", [[], [(0, 16)], [(-1, 16)], [(1.5, 16)]])
def test_invalid_geometry_does_not_produce_a_budget(sizes):
    with pytest.raises(ValueError):
        cache_bytes(sizes)


def test_training_bound_uses_actual_four_head_profile_and_refuses_over_cap():
    profile = {"passed": True, "cache": {"fill_seconds": 116., "teacher_seconds_including_RGB_verification": [2.35]},
               "four_head_step_seconds": [.17, .174], "selection8_four_head_seconds": .82}
    assert fit_timeout(profile) == 360
    profile["four_head_step_seconds"] = [2.]
    with pytest.raises(ValueError, match="exceeds"):
        fit_timeout(profile)
