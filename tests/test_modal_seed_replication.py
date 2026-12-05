"""A strong old/best seed must never override a failed new paired seed."""
import json
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from modal_seed_replication import gates_for  # noqa: E402


def metrics(value):
    return dict.fromkeys(("all", "regular", "shift"), value)


def rows():
    return {c: {"aupro_005": {"mean_std_s1": metrics(.65), "mean_std_s2": metrics(.65),
                              "mean_hm_s1": metrics(.69), "mean_hm_s2": metrics(.69),
                              "mean_std_s0": metrics(.01), "mean_hm_s0": metrics(.99), "pca_mean": metrics(.64)}}
            for c in ("sheet_metal", "wallplugs")}


def config():
    return json.loads((ROOT / "configs/experiments/modal/round14-seed-screen-v1.json").read_text())


def test_old_seed_is_excluded_from_every_new_seed_gate():
    original = rows()
    altered = deepcopy(original)
    for row in altered.values():
        row["aupro_005"].update(mean_std_s0=metrics(.99), mean_hm_s0=metrics(.01))
    assert gates_for(original, config()) == gates_for(altered, config())
    assert all(g["passes_fusion_pilot"] for g in gates_for(original, config()).values())


def test_pooled_gain_cannot_hide_one_failed_seed():
    data = rows()
    for row in data.values():
        row["aupro_005"].update(mean_hm_s1=metrics(.655), mean_hm_s2=metrics(.73))
    gates = gates_for(data, config())
    assert gates["new_seed_mean"]["passes_fusion_pilot"]
    assert not gates["s1_paired"]["passes_fusion_pilot"]


def test_macro_gain_cannot_hide_a_category_regression():
    data = rows()
    data["sheet_metal"]["aupro_005"]["mean_hm_s1"] = metrics(.60)
    data["wallplugs"]["aupro_005"]["mean_hm_s1"] = metrics(.78)
    gate = gates_for(data, config())["s1_paired"]
    assert gate["checks"]["macro_aupro"]
    assert not gate["checks"]["worst_category"] and not gate["passes_fusion_pilot"]


def test_pca_safeguard_is_required_even_when_paired_gain_passes():
    data = rows()
    for row in data.values():
        row["aupro_005"]["pca_mean"] = metrics(.75)
    gates = gates_for(data, config())
    assert gates["s1_paired"]["passes_fusion_pilot"]
    assert not gates["s1_balanced_mean"]["passes_fusion_pilot"]
