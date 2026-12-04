"""Render matched-layer causal controls, GT diagnostics and measured normal optimization."""

from __future__ import annotations

import json
from pathlib import Path

from report_round5 import collect

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def closed(study):
    folder = STUDIES / study
    result, receipt = collect(study)
    calls = load(folder / "calls.json")
    unstarted, unresolved = [], []
    for row in receipt["reservations_without_attempt_receipt"]:
        stage = row["action"]
        target = unstarted if not (folder / "started" / (stage + ".json")).exists() and stage not in calls else unresolved
        target.append(row)
    return {"result": result, "receipt": receipt, "known_unstarted_slots": unstarted,
            "unresolved_started_reservations": unresolved}


def main():
    import numpy as np

    replay, pca = closed("round9-replay"), closed("round9-layer-controls")
    studies = {"round9-replay": replay, "round9-layer-controls": pca}
    if (STUDIES / "round9-fixed-mean/final-billing-and-apps.json").exists():
        studies["round9-fixed-mean"] = closed("round9-fixed-mean")
    result = pca["result"] or {}
    cats = ["sheet_metal", "wallplugs"]
    control_pairs = {
        "smoothing_fixed_scales": ("anchor64_s0", "anchor64_s4_fixed"),
        "recalibration_after_smoothing": ("anchor64_s4_fixed", "anchor64_s4_cal"),
        "fit64_to48_same_late_features": ("anchor64_s4_cal", "late48_s4"),
        "late_to_group_same48": ("late48_s4", "group48_s4"),
        "pointwise_minus_group_pca_descriptive": ("group48_s4", "pointwise"),
        "contextual_minus_pointwise": ("pointwise", "contextual"),
    }
    comparisons, band_rates = {}, {}
    if result.get("public_evaluated"):
        for label, (control, candidate) in control_pairs.items():
            differences = {c: {s: result["categories"][c]["aupro_005"][candidate][s] - result["categories"][c]["aupro_005"][control][s]
                               for s in ("all", "regular", "shift")} for c in cats}
            comparisons[label] = {"control": control, "candidate": candidate, "per_category": differences,
                                  "macro": {s: sum(d[s] for d in differences.values()) / len(cats) for s in ("all", "regular", "shift")}}
        for c in cats:
            row = result["categories"][c]
            exposure = row["geometry_exposure"]["groups"]["all"]
            areas = exposure["background_distance_bands_le4_le16_le64_over64"]
            assert sum(areas) == exposure["background_pixels"]
            band_rates[c] = {}
            for arm, d in row["diagnostics"].items():
                a = d["anomalous_all"]
                assert a["gt_pixels"] == exposure["gt_pixels"] and a["background_pixels"] == exposure["background_pixels"]
                fp = a["fp_distance_bands_le4_le16_le64_over64"]
                assert sum(fp) == a["fp"]
                band_rates[c][arm] = {"background_band_pixels": areas, "fp_band_pixels": fp,
                                      "band_false_positive_rates": [x / n if n else None for x, n in zip(fp, areas)],
                                      "background_fraction_over64": areas[-1] / sum(areas),
                                      "fp_fraction_over64": fp[-1] / max(1, sum(fp))}
    smoke = load(STUDIES / "round9-layer-controls/smoke.json")
    optimization = {}
    for c, r in smoke["categories"].items():
        teacher = {k: float(np.median(v)) for k, v in r["teacher_seconds"].items()}
        step = {k: float(np.median(v)) for k, v in r["pointwise_full_vs_cache_step_seconds"].items()}
        optimization[c] = {"teacher_median_seconds": teacher, "step_median_seconds": step,
                           "early_stop_time_reduction_fraction": 1 - teacher["early"] / teacher["full"],
                           "cache_hit_step_speed_ratio": step["full"] / step["host_cache"],
                           "group_bit_equal": r["group_bit_equal"], "parity": r["parity"],
                           "optimization_probe_passed": r["optimization_probe_passed"],
                           "scope": r["scope"]}
    summary = {"studies": studies, "controlled_comparisons": comparisons, "exposure_normalized_fp_bands": band_rates,
               "normal_optimization": optimization, "normal_spectrum": load(STUDIES / "round9-spectrum.json"),
               "scope": "Reused two-category development; fixed-threshold GT diagnostics are descriptive. Cache timing is a normal one-original microbenchmark, not full training speedup",
               "production_promotion": False, "private_submission": False}
    (STUDIES / "round9-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    arms = ["anchor64_s0", "anchor64_s4_fixed", "anchor64_s4_cal", "late48_s4", "group48_s4", "pointwise", "contextual"]
    labels = ["PCA64 late / sigma0", "+sigma4 / frozen scales", "+sigma4 / recalibrated", "PCA48 late / sigma4", "PCA48 groups / sigma4", "R33 pointwise (cached)", "R33 contextual (cached)"]
    if result.get("public_evaluated"):
        values = np.array([[result["categories"][c]["aupro_005"][a]["all"] for c in cats] for a in arms])
        mean = studies.get("round9-fixed-mean", {}).get("result")
        if mean and mean.get("public_evaluated"):
            values = np.vstack([values, [mean["categories"][c]["aupro_005"]["mean"]["all"] for c in cats]])
            labels.append("R35 fixed mean50/50")
        delta = values - values[0]
        limit = max(0.05, float(np.abs(delta).max()))
        im = axes[0, 0].imshow(delta, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        for i in range(len(values)):
            for j in range(2):
                axes[0, 0].text(j, i, f"{values[i, j]:.4f} ({delta[i, j]:+.4f})", ha="center", va="center", fontsize=8,
                                color="white" if abs(delta[i, j]) > 0.65 * limit else "black")
        axes[0, 0].set_yticks(range(len(labels)), labels, fontsize=8)
        axes[0, 0].set_xticks(range(2), cats)
        fig.colorbar(im, ax=axes[0, 0], label="AU-PRO delta vs frozen anchor")
    axes[0, 0].set_title("AU-PRO@0.05: absolute value (delta)")
    frozen = load(STUDIES / "round9-replay/wallplugs/replay.json")["diagnostics"]
    x = np.arange(3)
    for i, (key, label) in enumerate((("background_false_positive_rate", "Background FPR"), ("positive_pixel_recall", "GT pixel recall"))):
        vals = [frozen[a]["anomalous_regular"][key] for a in ("pca", "pointwise", "contextual")]
        bars = axes[0, 1].bar(x + (i - 0.5) * 0.34, vals, 0.34, label=label)
        axes[0, 1].bar_label(bars, labels=[f"{v:.1%}" for v in vals], fontsize=9, padding=2)
    axes[0, 1].set_xticks(x, ["PCA64", "Pointwise", "Contextual"])
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].legend(fontsize=9)
    axes[0, 1].set_title("Wallplugs regular/bad: diagnostic score>=1")
    if band_rates:
        for arm, label in (("anchor64_s0", "PCA64"), ("pointwise", "Pointwise"), ("contextual", "Contextual")):
            axes[1, 0].plot(range(4), band_rates["wallplugs"][arm]["band_false_positive_rates"], marker="o", label=label)
        axes[1, 0].set_xticks(range(4), ["<=4", "4-16", "16-64", ">64"])
        axes[1, 0].set_xlabel("Native distance to GT (pixels)")
        axes[1, 0].set_ylabel("FP / background pixels in distance band")
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].grid(alpha=0.2)
    axes[1, 0].set_title("Wall bad: exposure-normalized diagnostic FPR")
    for i, c in enumerate(cats):
        r = optimization[c]
        vals = [r["teacher_median_seconds"]["full"], r["teacher_median_seconds"]["early"],
                r["step_median_seconds"]["full"], r["step_median_seconds"]["host_cache"]]
        bars = axes[1, 1].bar(np.arange(4) + (i - 0.5) * 0.35, vals, 0.35, label=c)
        axes[1, 1].bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    axes[1, 1].set_xticks(range(4), ["Full teacher", "Early teacher", "Full step", "Cache-hit step"], fontsize=8)
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_ylabel("Seconds, median of3")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].set_title("Normal microbenchmark; one original/category\nCache fill excluded", fontsize=11)
    fig.suptitle("R34/R35: matched controls, frozen R33 diagnosis and normal optimization")
    for suffix in ("png", "svg"):
        path = ROOT / "reports/figures" / ("round9-layer-controls." + suffix)
        fig.savefig(path, dpi=170)
        if suffix == "svg":
            path.write_text("\n".join(s.rstrip() for s in path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    plt.close(fig)
    print(json.dumps({n: {"passed": s["result"].get("passed") if s["result"] else None,
                         "active_usd": s["receipt"]["measured_active_usd"],
                         "unresolved_started": len(s["unresolved_started_reservations"])} for n, s in studies.items()}))


if __name__ == "__main__":
    main()
