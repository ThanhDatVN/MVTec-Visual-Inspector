"""Summarize closed fixed-reference NN studies without inventing missing quality results."""

from __future__ import annotations

import json
from pathlib import Path

from report_round5 import collect

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(study):
    folder = STUDIES / study
    result, receipt = collect(study)
    result = result or {}
    launch = load(folder / "launch.json")
    smoke = load(folder / "smoke.json") if (folder / "smoke.json").exists() else None
    normals, fits, replays = {}, {}, {}
    for cat in launch["payload"]["contract"]["categories"]:
        path = folder / cat / "normal.json"
        if path.exists():
            normal = load(path)
            if smoke:
                assert normal["backend"] == smoke["backend"]
            normals[cat] = {
                k: normal[k]
                for k in (
                    "passed", "diagnostics", "nn_p95", "alpha_squared",
                    "pca_normal_p95_relative_errors", "peak_vram_gib", "test_images_opened",
                )
                if k in normal
            }
            normals[cat]["normal_records"] = len(normal["records"])
        path = folder / cat / "fit-receipt.json"
        if path.exists():
            fits[cat] = load(path)
        path = folder / cat / "replay.json"
        if path.exists():
            replays[cat] = load(path)
            assert replays[cat]["passed"] and not replays[cat]["projection_loaded"]
            assert replays[cat]["backend"] == launch["payload"]["pca_reference"]["categories"][cat]["backend"]
    calls = load(folder / "calls.json")
    unstarted, unresolved = [], []
    for row in receipt["reservations_without_attempt_receipt"]:
        stage = row["action"]
        if not (folder / "started" / (stage + ".json")).exists() and stage not in calls:
            unstarted.append({
                "stage": stage, "reserved_usd": row["reserved_usd"],
                "classification": "Preallocated slot never started; retained, not a failed/paid attempt",
            })
        else:
            unresolved.append(row)
    return {
        "result": result, "receipt": receipt, "normal_diagnostics": normals,
        "fits": fits, "smoke": smoke, "raw_normal_replays": replays, "known_unstarted_slots": unstarted,
        "unresolved_started_reservations": unresolved,
        "public_evaluated": result.get("public_evaluated", False),
    }


def main():
    names = ["round7-nn", "round7-nn-warm"]
    if (STUDIES / "round7-nn-baseline/final-billing-and-apps.json").exists():
        names.append("round7-nn-baseline")
    studies = {name: summarize(name) for name in names}
    summary = {
        "scope": "Reused two-category development data, one seed; no independent/private confirmation",
        "studies": studies, "production_promotion": False, "private_submission": False,
    }
    (STUDIES / "round7-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    normal = studies["round7-nn-warm"]["normal_diagnostics"]
    if normal:
        cats = list(normal)
        x = np.arange(len(cats))
        for i, (key, label) in enumerate((
            ("mean_illumination_retained_energy", "Illumination (gate <=0.8)"),
            ("mean_local_inside_retained_energy", "Local contrast (gate >=0.8)"),
        )):
            values = [normal[c]["diagnostics"][key] for c in cats]
            bars = axes[0].bar(x + (i - 0.5) * 0.35, values, 0.35, label=label)
            axes[0].bar_label(bars, fmt="%.3f", fontsize=9, padding=2)
        axes[0].axhline(0.8, color="black", linestyle="--", linewidth=1)
        axes[0].set_xticks(x, cats)
        axes[0].set_ylim(0, 1.15)
        axes[0].set_ylabel("Retained normal feature-change energy")
        axes[0].legend(fontsize=8, loc="lower center")
    else:
        axes[0].text(0.5, 0.5, "Stopped before completed normal diagnostics", ha="center")
        axes[0].set_axis_off()
    axes[0].set_title("Projection safety proxy (R30b)")
    quality = [(name, s["result"]) for name, s in studies.items() if s["public_evaluated"]]
    if quality:
        name, result = quality[-1]
        cats = list(result["categories"])
        arms = list(result["categories"][cats[0]]["aupro_005"])
        x = np.arange(len(cats))
        width = 0.8 / len(arms)
        for i, arm in enumerate(arms):
            values = [result["categories"][c]["aupro_005"][arm]["all"] for c in cats]
            bars = axes[1].bar(x + (i - (len(arms) - 1) / 2) * width, values, width, label=arm)
            axes[1].bar_label(bars, fmt="%.4f", fontsize=8, padding=2)
        axes[1].set_xticks(x, cats)
        axes[1].set_ylim(0, 1)
        axes[1].set_ylabel("AU-PRO @ FPR0.05")
        axes[1].legend(fontsize=8)
        axes[1].set_title(name + " (standalone, no B fusion)")
    else:
        axes[1].text(0.5, 0.5, "Public quality not evaluated\nSee engineering/normal gates", ha="center")
        axes[1].set_axis_off()
        axes[1].set_title("Quality evaluation status")
    fig.suptitle("Fixed original-space reference NN: two reused development categories")
    for suffix in ("png", "svg"):
        path = ROOT / "reports/figures" / ("round7-fixed-reference-nn." + suffix)
        fig.savefig(path, dpi=170)
        if suffix == "svg":
            path.write_text(
                "\n".join(s.rstrip() for s in path.read_text(encoding="utf-8").splitlines()) + "\n",
                encoding="utf-8",
            )
    plt.close(fig)
    print(json.dumps({name: {
        "public_evaluated": s["public_evaluated"], "passed": s["result"].get("passed"),
        "active_usd": s["receipt"]["measured_active_usd"],
        "unstarted_slots": len(s["known_unstarted_slots"]),
        "unresolved_started": len(s["unresolved_started_reservations"]),
    } for name, s in studies.items()}))


if __name__ == "__main__":
    main()
