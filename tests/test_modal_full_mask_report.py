import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_full_mask_report import decisions


def fixture():
    cfg = json.loads((Path(__file__).resolve().parents[1] / 'configs/experiments/modal/released-superadd-full-mask-screen-v1.json').read_text())
    policies = {policy: {subset: {'segf1': seg, 'classf1': .8, 'aupro_005': .7,
                                 'normal_image_fpr': fpr, 'image_counts': [10, fp, 0, 10 - fp]}
                         for subset in ('all', 'regular', 'shift')}
                for policy, seg, fpr, fp in (('control', .6, .5, 5), ('candidate', .65, .4, 4))}
    result = {'rows': {cat: copy.deepcopy(policies) for cat in cfg['all_categories']},
              'audit': {cat: {'copied_maps_byte_identical': True} for cat in cfg['all_categories']},
              'bootstrap': {'macro_segf1_delta_ci95': [.02, .08]}}
    return cfg, result


def test_positive_mean_cannot_override_single_category_segf1_regression():
    cfg, result = fixture()
    assert decisions(result, cfg)['passes_development_screen']
    result['rows']['can']['candidate']['all']['segf1'] = .54
    verdict = decisions(result, cfg)
    assert verdict['macro_segf1_delta'] > .01
    assert not verdict['checks']['worst_category_segf1']
    assert not verdict['passes_development_screen']


def test_classification_and_map_integrity_safeguards_reject_otherwise_positive_masks():
    cfg, result = fixture()
    result['rows']['fabric']['candidate']['all']['classf1'] = .7
    result['rows']['rice']['candidate']['all']['aupro_005'] = .6
    verdict = decisions(result, cfg)
    assert verdict['checks']['macro_segf1']
    assert not verdict['checks']['worst_category_classf1']
    assert not verdict['checks']['continuous_maps']
    assert not verdict['passes_development_screen']
