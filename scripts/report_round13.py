"""Audit full-cache parity, paired training, and the locked factorial quality gates."""
from __future__ import annotations

import json
import subprocess

from modal_pca_native_fusion_report import decision
from report_round11 import ROOT, STUDIES, closed, load


def main():
    stages, payloads = {}, {}
    for study in ("round13-cache-smoke", "round13-four-head-fit", "round13-four-head-screen"):
        if (STUDIES / study / "closeout.json").exists():
            stages[study], payloads[study] = closed(study)
    assert "round13-cache-smoke" in stages
    checks = {}
    for name, stage in stages.items():
        assert not stage["unresolved_started_reservations"]
        checks[name] = {"source_count": len(payloads[name]["sources"]), "zero_visible_tasks": True,
                        "unstarted_slots": len(stage["known_unstarted_slots"])}
    smoke = payloads["round13-cache-smoke"]
    cache_checks = {}
    for cat in smoke["contract"]["categories"]:
        profile = load(STUDIES / "round13-cache-smoke" / cat / "profile.json")
        rows = profile["cache"]["records"]
        assert [r["id"] for r in rows] == smoke["roles"][cat]["fit"] + smoke["roles"][cat]["selection"]
        assert len(rows) == 56 and not {r["id"] for r in rows} & set(smoke["roles"][cat]["audit"])
        assert all(r["roundtrip_bit_equal_and_strides_equal"] for r in rows)
        assert profile["cache"]["bytes"] == sum(r["bytes"] for r in rows)
        assert max(profile["cache_control_update_parity"].values()) == 0
        fixture = profile["fixture"]
        assert fixture["hard_loss_forward_absolute_error"] == 0 and fixture["prediction_gradient_max_abs_error"] < 1e-7
        assert set(fixture["parameter_counts"].values()) == {6838784} and fixture["initial_state_keys_and_values_equal"]
        assert fixture["equal_groups_projection_max_error"] < 1e-12 and fixture["antisymmetric_mean_change"] < 1e-12
        assert fixture["antisymmetric_split_change"] > 1e-8 and fixture["stable_tie_selection_passed"]
        assert profile["cache"]["maximum_observed_rss_gib"] <= 56 and profile["peak_vram_gib"] <= 60
        assert max(profile["four_head_step_seconds"]) <= 1.5 and profile["temporary_weights_discarded"]
        cache_checks[cat] = {"target_cache_gib": profile["cache"]["bytes"] / 2**30,
                             "maximum_rss_gib": profile["cache"]["maximum_observed_rss_gib"],
                             "cache_control_update_max_error": 0, "four_head_step_seconds": profile["four_head_step_seconds"]}
    fit_checks = {}
    if "round13-four-head-fit" in stages and stages["round13-four-head-fit"]["result"]:
        p = payloads["round13-four-head-fit"]
        for cat in p["contract"]["categories"]:
            fit = load(STUDIES / "round13-four-head-fit" / cat / "fit-receipt.json")
            old = load(STUDIES / "round8-reconstruction" / cat / "fit-receipt.json")
            profile = load(STUDIES / "round13-cache-smoke" / cat / "profile.json")
            assert fit["roles"] == p["roles"][cat] and fit["optimizer_steps_per_head"] == 500
            assert fit["fit_full_frame_exposure_counts"] == old["fit_full_frame_exposure_counts"]
            assert sum(fit["fit_full_frame_exposure_counts"].values()) == 500
            assert fit["cache"]["records"] == profile["cache"]["records"]
            assert set(fit["parameter_counts"].values()) == {6838784}
            assert fit["audit_opened_after_weight_lock"] and fit["validation_rgb_opened"] == fit["public_rgb_opened"] == 0
            assert fit["backend"] == profile["backend"] == old["backend"]
            assert fit["maximum_observed_host_rss_gib"] <= 56 and fit["peak_vram_gib"] <= 60
            assert all(v in (100, 200, 300, 400, 500) for v in fit["selected_step"].values())
            legacy_loss = {r["step"]: r["selection_loss"]["pointwise"] for r in old["history"]}
            errors = {r["step"]: abs(r["selection_loss"]["mean_std"] - legacy_loss[r["step"]]) for r in fit["history"]}
            fit_checks[cat] = {"passed": fit["passed"], "historical_control_state_max_abs": fit["historical_pointwise_selected_state_max_abs_difference"],
                               "historical_control_selection_loss_errors": errors, "selected_step": fit["selected_step"],
                               "maximum_observed_host_rss_gib": fit["maximum_observed_host_rss_gib"], "peak_vram_gib": fit["peak_vram_gib"]}
    result, effects = None, {}
    if "round13-four-head-screen" in stages:
        stage = stages["round13-four-head-screen"]
        result = stage["result"]
        p = payloads["round13-four-head-screen"]
        cfg = p["contract"]
        for cat in cfg["categories"]:
            folder = STUDIES / "round13-four-head-screen" / cat
            replay = load(folder / "replay.json")
            assert replay["passed"] and max(replay["absolute_errors"].values()) <= 1e-10 and replay["new_public_rgb_opened"] == 0
            if (folder / "normal.json").exists():
                normal = load(folder / "normal.json")
                fit = load(STUDIES / "round13-four-head-fit" / cat / "fit-receipt.json")
                assert normal["weights_sha256"] == fit["sha256"] and normal["backend"] == fit["backend"]
                if result and result.get("public_evaluated"):
                    inference = load(folder / "inference.json")
                    assert inference["weights_sha256"] == fit["sha256"] and inference["optimizer_steps"] == 0
                    assert [r["id"] for r in inference["records"]] == p["public_order"][cat]
                    assert max(v for row in inference["frozen_normal_replay"] for v in row["relative_rms"].values()) <= 1e-5
                    row = result["categories"][cat]
                    assert row["aupro_005"]["frozen_cosine"] == replay["aupro_005"]
                    if fit["historical_pointwise_selected_state_max_abs_difference"] == 0:
                        assert max(r["relative_rms"] for r in normal["historical_control_normal_errors"]) <= 1e-5
                        assert normal["historical_control_p95_relative_error"] <= 1e-6
                        assert max(abs(row["aupro_005"]["mean_std"][s] - row["aupro_005"]["frozen_cosine"][s]) for s in ("all", "regular", "shift")) <= 1e-10
        if result and result.get("public_evaluated"):
            gates = {}
            for label, control, rule in (("paired_control", "mean_std", "decision"), ("frozen_legacy", "frozen_cosine", "legacy_decision"),
                                          ("balanced_mean", "mean", "mean_decision"), ("routing_only", "split_std", "single_arm_decision"),
                                          ("mining_only", "mean_hm", "single_arm_decision")):
                pairs = {c: {"control": r["aupro_005"][control], "candidate": r["aupro_005"]["split_hm"]} for c, r in result["categories"].items()}
                gates[label] = decision({"replay_passed": True, "categories": pairs}, {**cfg, "decision": cfg[rule]})
            assert gates == result["gates"] and result["passed"] == all(g["passes_fusion_pilot"] for g in gates.values())
            assert not result["production_promotion"] and not result["new_masks_scored"]
            for row in result["categories"].values():
                for subset, value in row["factorial_interaction"].items():
                    a = row["aupro_005"]
                    assert abs(value - (a["split_hm"][subset] - a["split_std"][subset] - a["mean_hm"][subset] + a["mean_std"][subset])) < 1e-12
            for cat, row in result["categories"].items():
                effects[cat] = {}
                for subset in ("all", "regular", "shift"):
                    a = {n: values[subset] for n, values in row["aupro_005"].items()}
                    effects[cat][subset] = {
                        "routing_with_standard": a["split_std"] - a["mean_std"],
                        "mining_with_mean": a["mean_hm"] - a["mean_std"],
                        "routing_with_mining": a["split_hm"] - a["mean_hm"],
                        "mining_with_split": a["split_hm"] - a["split_std"],
                        "combination_vs_control": a["split_hm"] - a["mean_std"],
                        "interaction": row["factorial_interaction"][subset],
                    }
    if not result or not result.get("passed"):
        assert not (STUDIES / "round13-fusion/launch.json").exists()
    assert not subprocess.check_output(["git", "diff", "6108496", "--", "src", "configs/recipes", "scripts/modal_baseline.py"], cwd=ROOT)
    summary = {"stages": stages, "receipt_checks": checks, "full_cache_checks": cache_checks, "paired_fit_checks": fit_checks,
               "public_gates_recomputed": bool(result and result.get("public_evaluated")), "production_diff_from_6108496_empty": True,
               "conditional_f7_eligible": bool(result and result.get("passed")), "factorial_effects_descriptive": effects,
               "scope": "Reused development/one seed. Active worker estimates exclude controller/startup/storage/egress; normal stability is not anomaly accuracy"}
    (STUDIES / "round13-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if result and result.get("public_evaluated"):
        render(result)
    print(json.dumps({"stages": {n: {"root": s["receipt"]["root_call"], "worker_active_usd": s["budget"]["measured_active_usd"]} for n, s in stages.items()},
                      "checks": checks, "paired_fit_checks": fit_checks, "conditional_f7_eligible": summary["conditional_f7_eligible"]}))


def render(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    arms = ("mean_std", "split_std", "mean_hm", "split_hm")
    labels = ("Mean / standard", "Split / standard", "Mean / mining", "Split / mining (primary)")
    cats = ("sheet_metal", "wallplugs")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, cat in zip(axes[0], cats):
        fit = load(STUDIES / "round13-four-head-fit" / cat / "fit-receipt.json")
        for arm, label in zip(arms, labels):
            ax.plot([r["step"] for r in fit["history"]], [r["selection_loss"][arm] for r in fit["history"]], marker=".", label=label)
        ax.set_title(cat + ": normal checkpoint selection")
        ax.set_xlabel("Optimizer steps per head")
        ax.set_ylabel("Standard global cosine loss")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    x = np.arange(2)
    for j, (arm, label) in enumerate(zip((*arms, "mean"), (*labels, "PCA mean50/50"))):
        values = [result["categories"][c]["aupro_005"][arm]["all"] for c in cats]
        bars = axes[1, 0].bar(x + (j - 2) * .16, values, .16, label=label)
        axes[1, 0].bar_label(bars, fmt="%.3f", fontsize=7, rotation=90, padding=3)
    axes[1, 0].set_xticks(x, cats)
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].set_ylabel("AU-PRO@0.05")
    axes[1, 0].set_title("Anomaly quality: same paired originals")
    axes[1, 0].legend(fontsize=6, loc="lower left")
    for j, (arm, label) in enumerate(zip(arms, labels)):
        values = [result["categories"][c]["diagnostics"][arm]["normal_shift"]["background_false_positive_rate"] for c in cats]
        bars = axes[1, 1].bar(x + (j - 1.5) * .2, values, .2, label=label)
        axes[1, 1].bar_label(bars, labels=[f"{v:.1%}" for v in values], fontsize=8, rotation=90, padding=3)
    axes[1, 1].set_xticks(x, cats)
    axes[1, 1].set_ylim(0, .3)
    axes[1, 1].set_title("Normal-shift pixel FPR at score>=1\nDiagnostic, not deployed mask/F1", fontsize=10)
    axes[1, 1].legend(fontsize=6, loc="upper left")
    fig.suptitle("R40-R42: full normal cache, matched routing and cosine gradient allocation")
    for suffix in ("png", "svg"):
        path = ROOT / "reports/figures" / ("round13-routing-gradient." + suffix)
        fig.savefig(path, dpi=170)
        if suffix == "svg":
            path.write_text("\n".join(s.rstrip() for s in path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    main()
