"""Audit frozen-decoder provenance, scoring gates and fixed-threshold diagnostics."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from modal_pca_native_fusion_report import decision

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def closed(study):
    folder = STUDIES / study
    final, budget, launch, closeout = [load(folder / n) for n in
                                      ("final-billing-and-apps.json", "budget-ledger.json", "launch.json", "closeout.json")]
    assert final["root_call"]["status"] in ("completed", "failed") and all(final["source_checks"].values())
    assert closeout["owned_app_info"]["app_id"] == final["shutdown"]["app_id"]
    assert closeout["owned_app_info"]["lifecycle"]["state"] == "stopped" and closeout["visible_active_mvi_tasks"] == 0
    assert all(int(a["tasks"]) == 0 for a in final["apps"])
    assert all(hashlib.sha256((ROOT / "scripts" / n).read_bytes()).hexdigest() == sha for n, sha in launch["payload"]["sources"].items())
    assert budget["held_reservations_usd"] <= budget["cap_usd"]
    calls = load(folder / "calls.json")
    unstarted, unresolved = [], []
    for row in budget["reservations_without_attempt_receipt"]:
        target = unstarted if row["action"] not in calls and not (folder / "started" / (row["action"] + ".json")).exists() else unresolved
        target.append(row)
    # Unknown started exposure is retained and reported, never silently discarded.
    result = load(folder / "result.json") if (folder / "result.json").exists() else None
    return {"result": result, "receipt": final, "budget": budget, "closeout": closeout,
            "known_unstarted_slots": unstarted, "unresolved_started_reservations": unresolved}, launch["payload"]


def main():
    study = "round11-residual-scoring"
    stage, payload = closed(study)
    folder, cfg, result = STUDIES / study, payload["contract"], stage["result"]
    normal_checks, diagnostics = {}, {}
    for cat in cfg["categories"]:
        path = folder / cat / "normal.json"
        if not path.exists():
            continue
        normal = load(path)
        roles = payload["roles"][cat]
        fit = load(STUDIES / "round8-reconstruction" / cat / "fit-receipt.json")
        assert normal["weights_sha256"] == fit["sha256"]
        assert normal["backend"] == fit["backend"]
        assert normal["fit_ids"] == roles["fit"] and len(normal["fit_ids"]) == 48
        assert normal["fit_tokens"] == sum(r["tokens"] for r in normal["fit_records"])
        assert normal["optimizer_steps"] == normal["public_rgb_opened"] == 0
        assert [r["id"] for r in normal["records"]] == payload["normal_order"][cat]
        assert not set(normal["fit_ids"]) & set(payload["normal_order"][cat])
        maximum = max(r["cosine_relative_rms"] for r in normal["normal_cosine_replay"])
        assert normal["cosine_p95_relative_error"] <= cfg["normal_gate"]["cosine_p95_relative_error_max"]
        assert maximum <= cfg["normal_gate"]["normal_cosine_relative_rms_max"]
        assert max(normal["gpu_numpy_fixture_relative_errors"].values()) < 3e-6
        normal_checks[cat] = {"passed": normal["passed"], "cosine_normal_replay_max_rms": maximum,
                             "cosine_p95_relative_error": normal["cosine_p95_relative_error"], "alpha": normal["statistics"]["alpha"],
                             "peak_vram_gib": normal["peak_vram_gib"], "heldout": normal["heldout"]}
        if result and result.get("public_evaluated"):
            inference = load(folder / cat / "inference.json")
            assert inference["weights_sha256"] == fit["sha256"] and inference["backend"] == fit["backend"]
            assert inference["optimizer_steps"] == 0
            assert [r["id"] for r in inference["records"]] == payload["public_order"][cat]
            assert max(v for r in inference["frozen_normal_replay"] for v in r["relative_rms"].values()) <= 1e-5
            replay = load(folder / cat / "replay.json")
            assert replay["passed"] and max(replay["absolute_errors"].values()) <= 1e-10
            assert replay["candidate_gt_scoring_opened"] is False
            row = result["categories"][cat]
            assert row["aupro_005"]["cosine"] == replay["aupro_005"]
            assert row["new_optimizer_steps"] == 0
            diagnostics[cat] = {n: {g: d for g, d in groups.items() if g.startswith("normal_")}
                                for n, groups in row["diagnostics"].items()}
    if result and result.get("public_evaluated"):
        recomputed = {}
        for name, control, rule in (("primary", "cosine", "decision"), ("pca_anchor", "anchor64_s0", "anchor_decision"),
                                     ("balanced_mean", "mean", "mean_decision"), ("residual_distribution", "aligned_l2", "distribution_decision")):
            pairs = {c: {"control": r["aupro_005"][control], "candidate": r["aupro_005"]["residual_z"]} for c, r in result["categories"].items()}
            recomputed[name] = decision({"replay_passed": True, "categories": pairs}, {**cfg, "decision": cfg[rule]})
        assert result["gates"] == recomputed
        assert result["passed"] == all(g["passes_fusion_pilot"] for g in recomputed.values())
        assert not result["new_masks_scored"] and not result["production_promotion"]
    if not result or not result.get("passed"):
        assert not (STUDIES / "round11-fusion/launch.json").exists(), "conditional F7 must remain unlaunched after failed primary"
    assert not subprocess.check_output(["git", "diff", "6108496", "--", "src", "configs/recipes", "scripts/modal_baseline.py"], cwd=ROOT)
    summary = {"study": stage, "normal_checks": normal_checks, "normal_pixel_diagnostics": diagnostics,
               "source_count": len(payload["sources"]), "production_diff_from_6108496_empty": True,
               "conditional_f7_eligible": bool(result and result.get("passed")),
               "scope": "Reused development, frozen weights, fit-normal statistics; normal pixel FPR at score>=1 is descriptive, no new mask/F1/private result"}
    (STUDIES / "round11-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if result and result.get("public_evaluated"):
        render(result, cfg, diagnostics)
    print(json.dumps({"status": stage["receipt"]["root_call"], "source_count": summary["source_count"], "normal_checks": normal_checks,
                      "active_usd": stage["budget"]["measured_active_usd"], "unresolved_started": len(stage["unresolved_started_reservations"]),
                      "conditional_f7_eligible": summary["conditional_f7_eligible"]}))


def render(result, cfg, diagnostics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cats = cfg["categories"]
    arms = ("anchor64_s0", "mean", "cosine", "aligned_l2", "residual_z")
    labels = ("PCA64", "PCA mean50/50", "Frozen cosine", "Aligned L2", "Residual distribution")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    x = np.arange(len(cats))
    for j, (arm, label) in enumerate(zip(arms, labels)):
        vals = [result["categories"][c]["aupro_005"][arm]["all"] for c in cats]
        bars = axes[0].bar(x + (j - 2) * .16, vals, .16, label=label)
        axes[0].bar_label(bars, fmt="%.3f", fontsize=7, rotation=90, padding=3)
    axes[0].set_xticks(x, cats)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("AU-PRO@0.05")
    axes[0].set_title("Same frozen decoder; two scoring changes")
    axes[0].legend(fontsize=7, loc="lower left")
    old = {c: load(STUDIES / "round9-replay" / c / "replay.json")["diagnostics"]["pointwise"] for c in cats}
    values = []
    for arm in ("cosine", "aligned_l2", "residual_z"):
        values.append([(old[c] if arm == "cosine" else diagnostics[c][arm])["normal_" + s]["background_false_positive_rate"]
                       for c in cats for s in ("regular", "shift")])
    matrix = np.array(values)
    axes[1].imshow(matrix, vmin=0, vmax=max(.3, float(matrix.max())), cmap="Oranges", aspect="auto")
    for (i, j), v in np.ndenumerate(matrix):
        axes[1].text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=10)
    axes[1].set_xticks(range(4), ["Metal\nregular", "Metal\nshift", "Wall\nregular", "Wall\nshift"], fontsize=9)
    axes[1].set_yticks(range(3), ["Cosine", "Aligned L2", "Residual distribution"])
    axes[1].set_title("Normal pixel FPR: diagnostic score>=1\nNot deployed masks or server F1", fontsize=10)
    fig.suptitle("R37: normal-only residual statistics, reused development categories")
    for suffix in ("png", "svg"):
        path = ROOT / "reports/figures" / ("round11-residual-scoring." + suffix)
        fig.savefig(path, dpi=170)
        if suffix == "svg":
            path.write_text("\n".join(s.rstrip() for s in path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    main()
