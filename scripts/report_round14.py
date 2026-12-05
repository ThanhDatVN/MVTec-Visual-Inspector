"""Audit seed pairing, cross-account replay and fixed-seed actual-F7 activation."""
from __future__ import annotations

import hashlib
import json
import subprocess

from modal_pca_native_fusion_report import decision
from modal_seed_replication import gates_for
from report_round11 import ROOT, STUDIES, closed, load


def main():
    stages, payloads = {}, {}
    for study in ("round14-warm", "round14-seed-fit", "round14-seed-screen", "round14-fusion"):
        if (STUDIES / study / "closeout.json").exists():
            stages[study], payloads[study] = closed(study)
            assert not stages[study]["unresolved_started_reservations"]
    ref = STUDIES / "round14-assets/reference.json"
    transfer = load(STUDIES / "round14-assets/transfer.json")
    assert hashlib.sha256(ref.read_bytes()).hexdigest() == transfer["reference_sha256"]
    assert transfer["source_account"] == 3 and transfer["destination_account"] == 4
    reference = load(ref)
    assert reference["total_blob_bytes"] < 600_000_000 and transfer["archive"]["bytes"] < 1_500_000_000
    warm = stages["round14-warm"]["result"]
    assert warm["passed"] and warm["public_rgb_decoded"] == 0 and warm["prepared"]["gpu_calls"] == 0
    assert warm["verified_public_files"] == len(transfer["archive"]["files"]) == 624
    assert warm["prepared"]["sha256"] == payloads["round14-warm"]["contract"]["checkpoint_sha256"]
    fit_checks = {}
    if "round14-seed-fit" in stages:
        p = payloads["round14-seed-fit"]
        for cat in p["contract"]["categories"]:
            path = STUDIES / "round14-seed-fit" / cat / "fit-receipt.json"
            if not path.exists():
                continue
            f = load(path)
            assert f["roles"] == p["roles"][cat] and f["optimizer_steps_per_head"] == 500
            assert f["cache"]["records"] == p["profile_records"][cat] and f["cache_matches_r40_all_56"]
            assert f["backend"] == p["pca_reference"]["categories"][cat]["backend"]
            assert set(f["parameter_counts"].values()) == {6838784} and set(f["parameter_counts"]) == set(p["design"]["arms"])
            assert f["audit_opened_after_weight_lock"] and f["paired_initialization_equal"]
            assert f["public_rgb_opened"] == f["validation_rgb_opened"] == 0
            assert f["maximum_observed_host_rss_gib"] <= 56 and f["peak_vram_gib"] <= 60
            assert len(set(f["paired_draw_sha256"].values())) == 2
            for counts in f["fit_full_frame_exposure_counts"].values():
                assert set(counts) == set(f["roles"]["fit"]) and sum(counts.values()) == 500 and set(counts.values()) == {10, 11}
            for name, check in f["checks"].items():
                assert check["passed"] and check["selected_initial_loss_ratio"] <= .6 and check["mean_audit_loss"] <= .6
                assert check["minimum_group_audit_spatial_std_ratio"] >= .05
                assert f["selected_step"][name] in (100, 200, 300, 400, 500)
            fit_checks[cat] = {"passed": f["passed"], "selected_steps": f["selected_step"], "paired_draws_distinct": True,
                                "host_rss_gib": f["maximum_observed_host_rss_gib"], "peak_vram_gib": f["peak_vram_gib"]}
    result, seed_summary = None, {}
    if "round14-seed-screen" in stages:
        p = payloads["round14-seed-screen"]
        result = stages["round14-seed-screen"]["result"]
        for cat in p["contract"]["categories"]:
            folder = STUDIES / "round14-seed-screen" / cat
            if not (folder / "normal.json").exists():
                continue
            normal = load(folder / "normal.json")
            fit = load(STUDIES / "round14-seed-fit" / cat / "fit-receipt.json")
            assert normal["weights_sha256"] == fit["sha256"] and normal["backend"] == fit["backend"]
            assert max(v for r in normal["seed0_normal_replay"] for v in r["relative_rms"].values()) <= 1e-5
            assert max(normal["seed0_p95_relative_errors"].values()) <= 1e-6
            if result and result.get("public_evaluated"):
                replay, infer = [load(folder / n) for n in ("replay.json", "inference.json")]
                assert replay["passed"] and not replay["new_seed_gt_scored"]
                assert max(v for r in replay["absolute_errors"].values() for v in r.values()) <= 1e-10
                assert [r["id"] for r in infer["records"]] == p["public_order"][cat] and infer["optimizer_steps"] == 0
                assert infer["weights_sha256"] == fit["sha256"] and infer["backend"] == fit["backend"]
                assert max(v for r in infer["frozen_normal_replay"] for v in r["relative_rms"].values()) <= 1e-5
                for arm in ("mean_std", "mean_hm"):
                    assert result["categories"][cat]["aupro_005"][arm + "_s0"] == replay["aupro_005"][arm + "_s0"]
                    assert max(abs(replay["aupro_005"][arm + "_s0"][s] - reference["categories"][cat]["expected_metrics"][arm][s]) for s in ("all", "regular", "shift")) <= 1e-10
        if result and result.get("public_evaluated"):
            gates = gates_for(result["categories"], p["contract"])
            assert gates == result["gates"] and result["passed"] == all(g["passes_fusion_pilot"] for g in gates.values())
            assert not result["production_promotion"] and not result["new_masks_scored"]
            for seed in (0, 1, 2):
                seed_summary[seed] = {s: {method: sum(r["aupro_005"][f"mean_{method}_s{seed}"][s] for r in result["categories"].values()) / 2
                                         for method in ("std", "hm")} for s in ("all", "regular", "shift")}
                for values in seed_summary[seed].values():
                    values["delta"] = values["hm"] - values["std"]
    if not result or not result.get("passed"):
        assert not (STUDIES / "round14-fusion/launch.json").exists()
    fusion = stages.get("round14-fusion", {}).get("result")
    if fusion:
        assert result["passed"]
        cfg, p = payloads["round14-fusion"]["contract"], payloads["round14-fusion"]
        assert decision({"replay_passed": True, "categories": fusion["categories"]}, cfg) == fusion["primary_gate"]
        assert fusion["passed"] == fusion["primary_gate"]["passes_fusion_pilot"]
        for cat, row in fusion["categories"].items():
            folder = STUDIES / "round14-fusion" / cat
            replay = load(folder / "replay.json")
            assert replay["mean_arrays_opened"] == 0 and max(replay["absolute_errors"].values()) <= 1e-10
            assert replay["aupro_005"] == row["control"] and not row["new_teacher_inference"]
            assert [r["id"] for r in load(folder / "inference.json")["records"]] == p["public_order"][cat]
            assert row["support_diagnostic"]["boost_changed"] == row["support_diagnostic"]["boost_increased"] + row["support_diagnostic"]["boost_decreased"]
    assert not subprocess.check_output(["git", "diff", "6108496", "--", "src", "configs/recipes", "scripts/modal_baseline.py"], cwd=ROOT)
    summary = {"stages": stages, "fit_checks": fit_checks, "seed_macro_summary": seed_summary,
               "public_gates_recomputed": bool(result and result.get("public_evaluated")), "conditional_f7_eligible": bool(result and result.get("passed")),
               "f7_decision_recomputed": bool(fusion), "production_diff_from_6108496_empty": True,
               "scope": "Training-seed variation on fixed normal roles and reused two-category development; no private/top100 claim"}
    (STUDIES / "round14-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if result and result.get("public_evaluated"):
        render(result, seed_summary, fusion)
    print(json.dumps({"stages": {n: {"root": s["receipt"]["root_call"], "worker_active_usd": s["budget"]["measured_active_usd"]} for n, s in stages.items()},
                      "fit_checks": fit_checks, "seed_macro_summary": seed_summary, "conditional_f7_eligible": summary["conditional_f7_eligible"]}))


def render(result, seeds, fusion):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3 if fusion else 2, figsize=(15 if fusion else 11, 4.8), layout="constrained")
    x = np.arange(3)
    for j, (method, label) in enumerate((("std", "Paired control"), ("hm", "Fixed hard-mining"))):
        bars = axes[0].bar(x + (j - .5) * .35, [seeds[s]["all"][method] for s in (0, 1, 2)], .35, label=label)
        axes[0].bar_label(bars, fmt="%.4f", fontsize=9, padding=3)
    axes[0].set_xticks(x, ["Seed0 (known)", "Seed1 (new)", "Seed2 (new)"])
    axes[0].set_ylim(0, .9)
    axes[0].set_ylabel("Macro AU-PRO@0.05")
    axes[0].set_title("R46 seed replication: " + ("PASS" if result["passed"] else "FAIL"))
    axes[0].legend(fontsize=8, loc="lower left")
    cats = ("sheet_metal", "wallplugs")
    for j, cat in enumerate(cats):
        values = [result["categories"][cat]["aupro_005"][f"mean_hm_s{s}"]["all"] - result["categories"][cat]["aupro_005"][f"mean_std_s{s}"]["all"] for s in (0, 1, 2)]
        bars = axes[1].bar(x + (j - .5) * .35, values, .35, label=cat)
        axes[1].bar_label(bars, fmt="%+.4f", fontsize=9, padding=3)
    axes[1].axhline(0, color="black", linewidth=.8)
    axes[1].set_xticks(x, ["Seed0", "Seed1", "Seed2"])
    axes[1].set_ylabel("Paired AU-PRO delta")
    axes[1].set_title("Both categories, no best-seed selection")
    axes[1].legend(fontsize=8)
    if fusion:
        for j, (method, label) in enumerate((("control", "Historical F7"), ("candidate", "Fixed seed0 mining F7"))):
            bars = axes[2].bar(np.arange(2) + (j - .5) * .35, [fusion["categories"][c][method]["all"] for c in cats], .35, label=label)
            axes[2].bar_label(bars, fmt="%.4f", fontsize=9, padding=3)
        axes[2].set_xticks(np.arange(2), cats)
        axes[2].set_ylim(0, .9)
        axes[2].set_ylabel("AU-PRO@0.05")
        axes[2].set_title("R47 actual-F7: " + ("PASS" if fusion["passed"] else "FAIL"))
        axes[2].legend(fontsize=8, loc="lower left")
    fig.suptitle("R44-R47: mining-only follow-up; reused development, fixed normal roles")
    for suffix in ("png", "svg"):
        path = ROOT / "reports/figures" / ("round14-seed-replication." + suffix)
        fig.savefig(path, dpi=170)
        if suffix == "svg":
            path.write_text("\n".join(s.rstrip() for s in path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    main()
