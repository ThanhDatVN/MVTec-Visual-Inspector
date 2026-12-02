import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_native_cnn_report import decisions


def fixture():
    cfg = json.loads((Path(__file__).resolve().parents[1] / 'configs/experiments/modal/native-cnn-pilot-v1.json').read_text())
    arms = {mode: {'primary_mask': {s: {'segf1': seg, 'classf1': .8} for s in ('all', 'regular', 'shift')},
                   'metrics': {'aupro_005': .7}} for mode, seg in (('resize1280', .6), ('native', .65))}
    return cfg, {'categories': {cat: {'rows': copy.deepcopy(arms)} for cat in cfg['categories']}}


def test_native_average_gain_does_not_override_category_regression():
    cfg, result = fixture()
    assert decisions(result, cfg)['passes_development_pilot']
    result['categories']['sheet_metal']['rows']['native']['primary_mask']['all']['segf1'] = .73
    result['categories']['wallplugs']['rows']['native']['primary_mask']['all']['segf1'] = .56
    verdict = decisions(result, cfg)
    assert verdict['checks']['macro_segf1']
    assert not verdict['checks']['worst_category_segf1']
    assert not verdict['passes_development_pilot']


def test_native_classification_or_map_decline_rejects_segmentation_gain():
    cfg, result = fixture()
    result['categories']['wallplugs']['rows']['native']['primary_mask']['all']['classf1'] = .7
    result['categories']['sheet_metal']['rows']['native']['metrics']['aupro_005'] = .65
    verdict = decisions(result, cfg)
    assert verdict['checks']['macro_segf1']
    assert not verdict['checks']['macro_classf1']
    assert not verdict['checks']['macro_aupro']
    assert not verdict['passes_development_pilot']
