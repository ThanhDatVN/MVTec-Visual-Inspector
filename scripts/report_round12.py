"""Verify the new image-wise location mechanism against the frozen distribution score."""
from __future__ import annotations

import argparse
import json
import subprocess

from modal_pca_native_fusion_report import decision
from report_round11 import ROOT, STUDIES, closed, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="round12-robust-location", choices=("round12-robust-location", "round12-robust-location-stable"))
    args = parser.parse_args()
    stage, payload = closed(args.study)
    folder = STUDIES / args.study
    cfg, result = payload["contract"], stage["result"]
    normal_checks = {}
    for cat in cfg["categories"]:
        path = folder / cat / "normal.json"
        if not path.exists():
            continue
        normal = load(path)
        parent = load(STUDIES / "round11-residual-scoring" / cat / "normal.json")
        assert normal["backend"] == parent["backend"] and normal["weights_sha256"] == parent["weights_sha256"]
        assert normal["statistics_source_sha256"] == parent["statistics"]["sha256"]
        assert normal["fit_ids"] == parent["fit_ids"] == payload["roles"][cat]["fit"]
        assert normal["optimizer_steps"] == normal["public_rgb_opened"] == 0
        assert [r["id"] for r in normal["records"]] == payload["normal_order"][cat]
        maximum = max(r["control_relative_rms"] for r in normal["normal_control_replay"])
        assert maximum <= cfg["normal_gate"]["normal_control_relative_rms_max"]
        assert normal["control_p95_relative_error"] <= cfg["normal_gate"]["control_p95_relative_error_max"]
        assert normal["gpu_fixture"]["numpy_cuda_location_max_abs"] < 1e-6
        normal_checks[cat] = {"passed": normal["passed"], "normal_control_max_rms": maximum,
                             "control_p95_relative_error": normal["control_p95_relative_error"], "heldout": normal["heldout"],
                             "peak_vram_gib": normal["peak_vram_gib"], "same_normal_variance_and_weights": True}
        if result and result.get("public_evaluated"):
            inference, replay = [load(folder / cat / n) for n in ("inference.json", "replay.json")]
            assert inference["backend"] == parent["backend"] and inference["weights_sha256"] == parent["weights_sha256"]
            assert inference["optimizer_steps"] == 0
            assert [r["id"] for r in inference["records"]] == payload["public_order"][cat]
            assert max(v for r in inference["frozen_normal_replay"] for v in r["relative_rms"].values()) <= 1e-5
            assert replay["passed"] and max(replay["absolute_errors"].values()) <= 1e-10
            assert replay["candidate_gt_scoring_opened"] is False
            assert replay["aupro_005"] == result["categories"][cat]["aupro_005"]["residual_z"]
    if result and result.get("public_evaluated"):
        gates = {}
        for name, control, rule in (("primary", "residual_z", "decision"), ("cosine", "cosine", "cosine_decision"),
                                     ("balanced_mean", "mean", "mean_decision")):
            pairs = {c: {"control": r["aupro_005"][control], "candidate": r["aupro_005"]["robust_location"]} for c, r in result["categories"].items()}
            gates[name] = decision({"replay_passed": True, "categories": pairs}, {**cfg, "decision": cfg[rule]})
        assert gates == result["gates"] and result["passed"] == all(g["passes_fusion_pilot"] for g in gates.values())
        assert not result["production_promotion"] and not result["new_masks_scored"]
        render(result, args.study)
    assert not subprocess.check_output(["git", "diff", "6108496", "--", "src", "configs/recipes", "scripts/modal_baseline.py"], cwd=ROOT)
    summary = {"study": stage, "normal_checks": normal_checks, "source_count": len(payload["sources"]),
               "production_diff_from_6108496_empty": True,
               "known_limitation": "Image-common residual fault can be erased, as the explicit unit counterexample shows. Feature offset invariance is not RGB illumination invariance or image-classification correctness."}
    (STUDIES / (args.study + "-summary.json")).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": stage["receipt"]["root_call"], "source_count": len(payload["sources"]), "normal_checks": normal_checks,
                      "active_usd": stage["budget"]["measured_active_usd"], "unresolved_started": len(stage["unresolved_started_reservations"])}))


def render(result, study):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cats = ["sheet_metal", "wallplugs"]
    labels = ("PCA mean50/50", "Frozen cosine", "Residual distribution", "Image-wise location")
    arms = ("mean", "cosine", "residual_z", "robust_location")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    x = np.arange(2)
    for j, (n, label) in enumerate(zip(arms, labels)):
        vals = [result["categories"][c]["aupro_005"][n]["all"] for c in cats]
        bars = axes[0].bar(x + (j - 1.5) * .19, vals, .19, label=label)
        axes[0].bar_label(bars, fmt="%.3f", fontsize=8, rotation=90, padding=3)
    axes[0].set_xticks(x, cats)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("AU-PRO@0.05")
    axes[0].set_title("One fixed image-wise nuisance estimator")
    axes[0].legend(fontsize=7, loc="lower left")
    parent = load(STUDIES / "round11-residual-scoring/result.json")["categories"]
    rates = []
    for c in cats:
        rates += [parent[c]["diagnostics"]["residual_z"]["normal_" + s]["background_false_positive_rate"] for s in ("regular", "shift")]
    after = [result["categories"][c]["diagnostics"]["robust_location"]["normal_" + s]["background_false_positive_rate"]
             for c in cats for s in ("regular", "shift")]
    xx = np.arange(4)
    for j, (values, label) in enumerate(((rates, "Constant normal mean"), (after, "Image-wise location"))):
        bars = axes[1].bar(xx + (j - .5) * .35, values, .35, label=label)
        axes[1].bar_label(bars, labels=[f"{v:.1%}" for v in values], fontsize=8, padding=3)
    axes[1].set_xticks(xx, ["Metal\nregular", "Metal\nshift", "Wall\nregular", "Wall\nshift"], fontsize=9)
    axes[1].set_ylim(0, max(.2, max(rates + after) * 1.25))
    axes[1].set_title("Normal pixel FPR at diagnostic score>=1\nNot server masks/F1", fontsize=10)
    axes[1].legend(fontsize=8)
    fig.suptitle("R39: reused development; uniform global faults remain a known limitation")
    for suffix in ("png", "svg"):
        path = ROOT / "reports/figures" / (study + "." + suffix)
        fig.savefig(path, dpi=170)
        if suffix == "svg":
            path.write_text("\n".join(s.rstrip() for s in path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    main()
