import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_pca_native_fusion_report import decision


def test_fusion_gain_cannot_override_replay_or_worst_category_gate():
    cfg = {'categories': ['a', 'b'], 'decision': {'macro_aupro_delta_min': .015,
           'worst_category_aupro_delta_min': -.02, 'regular_shift_macro_delta_min': 0}}
    result = {'replay_passed': True, 'categories': {
        c: {'control': dict.fromkeys(('all', 'regular', 'shift'), .5),
            'candidate': dict.fromkeys(('all', 'regular', 'shift'), score)} for c, score in (('a', .6), ('b', .47))}}
    assert not decision(result, cfg)['passes_fusion_pilot']
    result['categories']['b']['candidate'] = dict.fromkeys(('all', 'regular', 'shift'), .5)
    assert decision(result, cfg)['passes_fusion_pilot']
    result['replay_passed'] = False
    assert not decision(result, cfg)['passes_fusion_pilot']
