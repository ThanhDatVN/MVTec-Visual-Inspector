import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_component_preserving_mask import apply_preserving_components, erode_preserving_components

from inspector.postproc.binarize import MaskRule, erode


def test_thin_region_survives_without_undoing_erosion_of_a_separate_large_region():
    mask = np.zeros((24, 24), dtype=bool)
    mask[2, 2:9] = True
    mask[10:21, 10:21] = True
    standard = erode(mask, 1)
    kept = erode_preserving_components(mask, 1)
    assert not standard[2].any()
    assert np.array_equal(kept[2], mask[2])
    assert np.array_equal(kept[9:], standard[9:])
    assert not np.any(kept & ~mask)


def test_unchanged_rule_cases_and_image_mark_remain_identical():
    score = np.zeros((16, 20), dtype=np.float32)
    score[5:12, 7:15] = 2.
    rule = MaskRule(closing_radius=0, erosion=0, fill=False, work_downscale=1, mark=.9)
    assert np.array_equal(apply_preserving_components(score, 1., rule), rule.apply(score, 1.))
    score.fill(.95)
    assert np.array_equal(apply_preserving_components(score, 1., rule), rule.apply(score, 1.))
    score.fill(0.)
    assert not apply_preserving_components(score, 1., rule).any()


def test_v5_image_decisions_are_preserved_while_pixel_masks_can_only_expand():
    rng = np.random.default_rng(17)
    rule = MaskRule(mark=.9)
    for shape in ((33, 45), (64, 80), (81, 97)):
        for scale in (.85, .95, 1.05, 2.):
            score = (rng.random(shape) * scale).astype(np.float32)
            old = rule.apply(score, 1.)
            new = apply_preserving_components(score, 1., rule)
            assert old.any() == new.any()
            assert not np.any(old & ~new)
