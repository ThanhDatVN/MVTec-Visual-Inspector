"""Render finalized native contextual-reconstruction evidence and conditional quality screen."""

from __future__ import annotations

import json
from pathlib import Path

from report_round5 import collect

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def finalized(study):
    folder = STUDIES / study
    result, receipt = collect(study)
    calls = load(folder / "calls.json")
    skipped, unresolved = [], []
    for row in receipt["reservations_without_attempt_receipt"]:
        stage = row["action"]
        if not (folder / "started" / (stage + ".json")).exists() and stage not in calls:
            skipped.append({"stage": stage, "reserved_usd": row["reserved_usd"],
                            "classification": "Preallocated never-started slot retained; not a failed/paid attempt"})
        else:
            unresolved.append(row)
    return {"result": result, "receipt": receipt, "known_unstarted_slots": skipped,
            "unresolved_started_reservations": unresolved}


def main():
    smoke = finalized("round8-reconstruction-smoke")
    smoke["smoke"] = load(STUDIES / "round8-reconstruction-smoke/smoke.json")
    train = finalized("round8-reconstruction")
    folder = STUDIES / "round8-reconstruction"
    launch = load(folder / "launch.json")
    cats = launch["payload"]["contract"]["categories"]
    fits, normals = {}, {}
    for cat in cats:
        path = folder / cat / "fit-receipt.json"
        if path.exists():
            fits[cat] = load(path)
            assert fits[cat]["backend"] == smoke["smoke"]["backend"]
        path = folder / cat / "normal.json"
        if path.exists():
            normal = load(path)
            assert normal["backend"] == smoke["smoke"]["backend"]
            normals[cat] = {k: normal[k] for k in ("passed", "p95", "pca_normal_p95_relative_errors",
                                                 "weights_sha256", "peak_vram_gib")}
            normals[cat]["records"] = len(normal["records"])
    train.update(fits=fits, calibration=normals)
    result = train["result"] or {}
    summary = {
        "scope": "Two reused AD2 development categories, one seed; normal learning/profiling is separate from anomaly quality",
        "smoke": smoke, "training": train, "public_evaluated": result.get("public_evaluated", False),
        "production_promotion": False, "private_submission": False,
    }
    (STUDIES / "round8-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    colors = {"pointwise": "#2878b5", "contextual": "#d76f13", "pca": "#31825c"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, cat in zip(axes[0], cats):
        fit = fits.get(cat)
        if fit:
            for arm in colors:
                if arm == "pca":
                    continue
                points = [(0, fit["initial_selection_loss"][arm])] + [(r["step"], r["selection_loss"][arm]) for r in fit["history"]]
                ax.plot(*zip(*points), marker="o", markersize=4, color=colors[arm], label=arm)
                ax.scatter([fit["selected_step"][arm]], [fit["selected_loss"][arm]], color=colors[arm], marker="*", s=100, zorder=5)
            ax.set_yscale("log")
            ax.set_xlabel("Optimizer steps/head (full native frames)")
            ax.set_ylabel("Mean selection-normal global cosine loss")
            ax.legend(fontsize=9)
            ax.grid(alpha=0.2)
        else:
            ax.text(0.5, 0.5, "No completed fit receipt", ha="center")
            ax.set_axis_off()
        ax.set_title(cat + ": 8 selection originals, no public selection")
    ax = axes[1, 0]
    if fits:
        x = np.arange(len(cats))
        for i, arm in enumerate(("pointwise", "contextual")):
            values = [fits[c]["checks"][arm]["minimum_group_mean_audit_spatial_std_ratio"] if c in fits else np.nan for c in cats]
            bars = ax.bar(x + (i - 0.5) * 0.35, values, 0.35, label=arm, color=colors[arm])
            ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        ax.axhline(0.05, linestyle="--", color="black", linewidth=1, label="Noncollapse gate >=0.05")
        ax.set_xticks(x, cats)
        ax.set_ylabel("Prediction / teacher spatial std (unit features)")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No completed locked-normal audit", ha="center")
        ax.set_axis_off()
    ax.set_title("8 audit originals opened after weight lock")
    ax = axes[1, 1]
    if summary["public_evaluated"]:
        x = np.arange(len(cats))
        for i, arm in enumerate(("pointwise", "contextual", "pca")):
            values = [result["categories"][c]["aupro_005"][arm]["all"] for c in cats]
            bars = ax.bar(x + (i - 1) * 0.25, values, 0.25, label=arm, color=colors[arm])
            ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=2)
        ax.set_xticks(x, cats)
        ax.set_ylim(0, 1)
        ax.set_ylabel("AU-PRO @ FPR0.05")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.55, "Public quality not evaluated\nStopped at normal/engineering gate", ha="center", va="center")
        ax.text(0.5, 0.3, str(train["receipt"]["root_call"].get("phase", "")), ha="center", fontsize=9)
        ax.set_axis_off()
    ax.set_title("Frozen checkpoint quality; no new masks/fusion")
    fig.suptitle("R32/R33: native grouped reconstruction, paired capacity and original roles")
    for suffix in ("png", "svg"):
        path = ROOT / "reports/figures" / ("round8-context-reconstruction." + suffix)
        fig.savefig(path, dpi=170)
        if suffix == "svg":
            path.write_text("\n".join(r.rstrip() for r in path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    plt.close(fig)
    print(json.dumps({"public_evaluated": summary["public_evaluated"], "passed": result.get("passed"),
                      "fit_passes": {c: f["passed"] for c, f in fits.items()},
                      "completed_active_usd": {"smoke": smoke["receipt"]["measured_active_usd"], "train": train["receipt"]["measured_active_usd"]},
                      "unresolved_started": len(train["unresolved_started_reservations"])}))


if __name__ == "__main__":
    main()
