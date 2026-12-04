"""Summarize completed R25/R26 receipts and render development comparisons."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def receipt(study):
    folder = STUDIES / study
    final = load(folder / "final-billing-and-apps.json")
    budget = load(folder / "budget-ledger.json")
    result = load(folder / "result.json")
    assert final["root_call"]["status"] == result["status"] == "completed"
    assert all(final["source_checks"].values())
    assert final["apps"] and all(int(a["tasks"]) == 0 for a in final["apps"])
    return result, {
        "result_sha256": hashlib.sha256((folder / "result.json").read_bytes()).hexdigest(),
        "source_checks": final["source_checks"],
        "apps": final["apps"],
        "billing_snapshot": final["billing"],
        "cap_usd": budget["cap_usd"],
        "held_reservations_usd": budget["held_reservations_usd"],
        "measured_active_usd": budget["measured_active_usd"],
        "reservations_without_attempt_receipt": budget["reservations_without_attempt_receipt"],
        "cost_scope": budget["scope"],
    }


def main():
    cls, cls_receipt = receipt("round4-cls")
    mass, mass_receipt = receipt("round4-component-mass")
    cls_cats = cls["categories"]
    mass_cats = mass["categories"]
    assert all(r["control_replay_passed"] for r in cls_cats.values())
    assert all(
        r["control_counts_exact"] and r["candidate_subset"] and r["score_maps_unchanged_sha_verified"]
        for r in mass_cats.values()
    )
    smoke = load(STUDIES / "round4-cls/smoke.json")
    assert smoke["passed"]
    fitting = {}
    for cat in cls_cats:
        folder = STUDIES / "round4-cls" / cat
        fit = load(folder / "fit-receipt.json")
        normal = load(folder / "normal.json")
        inference = load(folder / "inference.json")
        assert fit["backend"] == normal["backend"] == inference["backend"] == smoke["backend"]
        fitting[cat] = {"checks": fit["checks"], "backend": fit["backend"]}
    cls_metrics = {
        arm: {
            split: mean(r["aupro_005"][arm][split] for r in cls_cats.values())
            for split in ("all", "regular", "shift")
        }
        for arm in ("B", "raw", "cls", "Fraw", "Fcls")
    }
    mask_metrics = {
        arm: {
            split: {
                metric: mean(r["rows"][arm][split][metric] for r in mass_cats.values())
                for metric in ("segf1", "classf1", "normal_image_fpr")
            }
            for split in ("all", "regular", "shift")
        }
        for arm in ("control", "candidate")
    }
    summary = {
        "scope": "Reused public development data. No private upload or leaderboard inference.",
        "R25": {
            "categories": list(cls_cats),
            "macro_aupro_005": cls_metrics,
            "category_aupro_005": {c: r["aupro_005"] for c, r in cls_cats.items()},
            "mask_macro_deltas": cls["mask_macro_deltas"],
            "primary_gate": cls["primary_gate"],
            "passes_next_stage": cls["passes_next_stage"],
            "bootstrap": cls["bootstrap"],
            "fitting": fitting,
            "control_replays": {c: r["control_replay_passed"] for c, r in cls_cats.items()},
            "receipt": cls_receipt,
        },
        "R26": {
            "categories": list(mass_cats),
            "macro_masks": mask_metrics,
            "macro_deltas": mass["macro_deltas"],
            "category_masks": {c: r["rows"] for c, r in mass_cats.items()},
            "normal_calibration": {
                c: load(STUDIES / "round4-component-mass" / c / "normal.json") for c in mass_cats
            },
            "bootstrap": mass["bootstrap"],
            "checks": mass["checks"],
            "passed": mass["passed"],
            "control_replays": {c: r["control_counts_exact"] for c, r in mass_cats.items()},
            "score_maps_unchanged": {
                c: r["score_maps_unchanged_sha_verified"] for c, r in mass_cats.items()
            },
            "receipt": mass_receipt,
        },
    }
    target = STUDIES / "round4-summary.json"
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    cats = list(cls_cats)
    x = np.arange(len(cats))
    for i, (arm, label) in enumerate((("Fraw", "Raw PCA"), ("Fcls", "CLS-centered PCA"))):
        values = [cls_cats[c]["aupro_005"][arm]["all"] for c in cats]
        bars = axes[0].bar(x + (i - 0.5) * 0.34, values, 0.34, label=label)
        axes[0].bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    axes[0].set_xticks(x, cats)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("AU-PRO @ FPR 0.05")
    axes[0].set_title("R25: matched H100 fits, fixed bounded fusion")
    axes[0].legend(fontsize=8)

    reference = load(STUDIES / "round4-component-mass/launch.json")["payload"]["reference"]
    original = {
        m: mean(r["masks"]["control"]["all"][m] for r in reference["categories"].values())
        for m in ("segf1", "classf1", "normal_image_fpr")
    }
    metrics = list(original)
    x = np.arange(len(metrics))
    comparisons = (
        ("Frozen B", original),
        ("Bounded 7B", mask_metrics["control"]["all"]),
        ("Component filter", mask_metrics["candidate"]["all"]),
    )
    for i, (label, row) in enumerate(comparisons):
        bars = axes[1].bar(x + (i - 1) * 0.24, [row[m] for m in metrics], 0.24, label=label)
        axes[1].bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    axes[1].set_xticks(x, ["SegF1", "ClassF1", "Normal-image FPR\n(lower is better)"])
    axes[1].set_ylim(0, 1.15)
    axes[1].set_title("R26: eight categories, score arrays unchanged")
    axes[1].legend(fontsize=8)
    fig.suptitle("Paired study results on reused public development data")
    folder = ROOT / "reports/figures"
    folder.mkdir(exist_ok=True)
    for suffix in ("png", "svg"):
        path = folder / ("round4-cls-component." + suffix)
        fig.savefig(path, dpi=170)
        if suffix == "svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines())
                + "\n",
                encoding="utf-8",
            )
    plt.close(fig)
    print(json.dumps({"summary": str(target), "R25": cls_metrics, "R26": mask_metrics}))


if __name__ == "__main__":
    main()
