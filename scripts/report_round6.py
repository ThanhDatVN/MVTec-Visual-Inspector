"""Render finalized R29 proxy gates, optional quality results and budget evidence."""

from __future__ import annotations

import json
from pathlib import Path

from report_round5 import collect

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "reports/studies/modal/round6-response"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    result, receipt = collect("round6-response")
    result = result or {}
    launch = load(FOLDER / "launch.json")
    cats = launch["payload"]["contract"]["categories"]
    smoke = load(FOLDER / "smoke.json") if (FOLDER / "smoke.json").exists() else None
    diagnostics, fits = {}, {}
    for cat in cats:
        folder = FOLDER / cat
        if (folder / "normal.json").exists():
            n = load(folder / "normal.json")
            assert n["backend"] == smoke["backend"]
            diagnostics[cat] = {
                "passed": n["passed"],
                "diagnostics": n["diagnostics"],
                "alpha_squared": n["alpha_squared"],
                "max_raw_replay_rms": n["max_raw_replay_rms"],
                "peak_vram_gib": n["peak_vram_gib"],
                "normal_records": len(n["records"]),
            }
        if (folder / "fit-receipt.json").exists():
            f = load(folder / "fit-receipt.json")
            assert f["backend"] == smoke["backend"]
            fits[cat] = f["checks"]
    skipped = []
    for row in receipt["reservations_without_attempt_receipt"]:
        stage = row["action"]
        marker = FOLDER / "started" / (stage + ".json")
        if not marker.exists() and stage not in load(FOLDER / "calls.json"):
            skipped.append(
                {
                    "stage": stage,
                    "reserved_usd": row["reserved_usd"],
                    "classification": "preallocated slot not started, retained in ledger; not a failed attempt",
                }
            )
    summary = {
        "scope": "Reused development data; normal perturbation proxies do not establish anomaly quality.",
        "result": result,
        "receipt": receipt,
        "normal_diagnostics": diagnostics,
        "response_fits": fits,
        "known_unstarted_slots": skipped,
        "public_evaluated": result.get("public_evaluated", False),
        "production_promotion": False,
        "private_submission": False,
    }
    (FOLDER.parent / "round6-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    if diagnostics:
        names = list(diagnostics)
        x = np.arange(len(names))
        for i, (key, label) in enumerate(
            (
                ("mean_illumination_retained_energy", "Illumination (lower is better)"),
                ("mean_local_inside_retained_energy", "Local contrast (higher is better)"),
            )
        ):
            values = [diagnostics[c]["diagnostics"][key] for c in names]
            bars = axes[0].bar(x + (i - 0.5) * 0.34, values, 0.34, label=label)
            axes[0].bar_label(
                bars, fmt="%.3f", fontsize=8, label_type="center", color="white", fontweight="bold"
            )
        axes[0].axhline(
            0.8, color="black", linestyle="--", linewidth=1, label="Registered gate: 0.8"
        )
        axes[0].set_xticks(x, names)
        axes[0].set_ylim(0, 1.15)
        axes[0].set_ylabel("Retained change energy after projection")
        axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    else:
        axes[0].text(0.5, 0.5, "No completed normal diagnostics", ha="center", va="center")
        axes[0].set_axis_off()
    axes[0].set_title("Normal proxy gates, four held normal originals/category")
    if result.get("public_evaluated"):
        x = np.arange(len(cats))
        for i, (arm, label) in enumerate(
            (
                ("raw", "Raw PCA"),
                ("directional", "Directional correction"),
                ("scalar", "Scalar attenuation"),
            )
        ):
            values = [result["categories"][c]["aupro_005"][arm]["all"] for c in cats]
            bars = axes[1].bar(x + (i - 1) * 0.25, values, 0.25, label=label)
            axes[1].bar_label(bars, fmt="%.4f", fontsize=8, padding=2)
        axes[1].set_xticks(x, cats)
        axes[1].set_ylim(0, 1)
        axes[1].set_ylabel("AU-PRO @ FPR0.05")
        axes[1].legend(fontsize=8)
    else:
        axes[1].text(
            0.5,
            0.5,
            "Public quality not evaluated\nStopped before public queries\nSee normal-gate or execution receipts",
            ha="center",
            va="center",
            fontsize=11,
        )
        axes[1].set_axis_off()
    axes[1].set_title("Quality evaluation status")
    fig.suptitle("R29: fixed PCA reference and raw normal scales; B masks unchanged")
    for suffix in ("png", "svg"):
        path = ROOT / "reports/figures" / ("round6-response." + suffix)
        fig.savefig(path, dpi=170)
        if suffix == "svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines())
                + "\n",
                encoding="utf-8",
            )
    plt.close(fig)
    print(
        json.dumps(
            {
                "phase": result.get("phase", "result"),
                "public_evaluated": summary["public_evaluated"],
                "normal": {
                    c: {
                        "passed": r["passed"],
                        "illumination_retained": r["diagnostics"][
                            "mean_illumination_retained_energy"
                        ],
                        "local_retained": r["diagnostics"]["mean_local_inside_retained_energy"],
                        "alpha_squared": r["alpha_squared"],
                    }
                    for c, r in diagnostics.items()
                },
                "known_unstarted_slots": len(skipped),
                "primary_gate": result.get("primary_gate"),
            }
        )
    )


if __name__ == "__main__":
    main()
