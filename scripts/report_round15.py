"""Close out and independently validate the cached normal-tail factorial."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

from modal_tail_calibration import ARMS, SUBSETS, factorial_gates
from report_round11 import ROOT, STUDIES, closed, load

STUDY = "round15-tail-calibration"


def closeout():
    import modal

    folder = STUDIES / STUDY
    final = load(folder / "final-billing-and-apps.json")
    if os.environ.get("MVI_MODAL_ACCOUNT") != "3":
        raise ValueError("use modal_env account3")
    app_id = final["shutdown"]["app_id"]
    info = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "info", app_id, "--json"], text=True))
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    visible = [a for a in apps if a["description"].startswith("mvi-")]
    if info["app_id"] != app_id or info["lifecycle"]["state"] != "stopped" or any(int(a["tasks"]) for a in visible):
        raise ValueError("owned app not stopped or MVI tasks remain")
    billing = dataclasses.asdict(modal.Workspace.from_context().billing.summary())
    if float(billing["metered_cost"]) + 2 > 25:
        raise ValueError("account reserve breached")
    out = {"captured_at_utc": datetime.now(timezone.utc).isoformat(), "account": 3, "study": STUDY,
           "owned_app_info": info, "visible_mvi_apps": visible, "visible_active_mvi_tasks": 0, "billing": billing,
           "main_cap_usd": 25, "legacy_and_overhead_reserve_usd": 2,
           "scope": "Workspace cumulative meter; worker-active estimates exclude controller/build/storage/egress."}
    (folder / "closeout.json").write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"state": "stopped", "active_mvi_tasks": 0, "gross_usd": str(billing["metered_cost"])}))


def validate():
    stage, payload = closed(STUDY)
    folder, cfg, result = STUDIES / STUDY, payload["contract"], stage["result"]
    if stage["unresolved_started_reservations"]:
        raise ValueError("started worker missing receipt")
    checks = {}
    for cat in cfg["categories"]:
        normal_path = folder / cat / "normal.json"
        if not normal_path.exists():
            continue
        normal = load(normal_path)
        assert normal["passed"] and normal["normal_ids"] == payload["normal_order"][cat]
        assert normal["public_arrays_opened"] == normal["public_gt_opened"] == 0
        for name in ("pca", "mining"):
            q = normal[name]
            assert q["q99"] > q["q95"] > 0 and q["width"] == q["q99"] - q["q95"]
            assert q["source_split"] == "validation" and q["bins"] == 65536 and not q["image_fpr_claim"]
            assert q["originals"] == len(normal["normal_ids"])
            assert abs(q["q95"] - 1) <= cfg["normal_gate"]["q95_absolute_error_from_one_max"]
        checks[cat] = {name: normal[name] for name in ("pca", "mining")}
        if result:
            replay, scored = [load(folder / cat / n) for n in ("replay.json", "evaluation.json")]
            assert replay["passed"] and not replay["tail_arms_scored"] and scored["tail_arms_scored"]
            assert scored == result["categories"][cat]
            for data in (replay, scored):
                assert data["public_ids"] == payload["public_order"][cat] and data["images"] == len(data["public_ids"])
                assert max(v for r in data["absolute_errors"].values() for v in r.values()) <= 1e-10
                for name, target in (("pca_current", payload["expected_f7"]), ("mining_current", payload["expected_mining_f7"])):
                    assert all(abs(data["aupro_005"][name][s] - target[cat][s]) <= 1e-10 for s in SUBSETS)
                assert not data["new_teacher_inference"] and not data["new_masks_scored"] and data["public_rgb_opened"] == 0
    if result:
        verdict = factorial_gates(result["categories"], cfg, normal_passed=True, replay_passed=True)
        assert all(result[k] == v for k, v in verdict.items())
        assert not result["production_promotion"] and not result["private_submission"]
    summary = {"stage": stage, "normal_checks": checks, "quality_gates_recomputed": bool(result),
               "scope": "Two reused development categories; no new masks/private/top100 result"}
    (STUDIES / "round15-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"root": stage["receipt"]["root_call"], "worker_active_usd": stage["budget"]["measured_active_usd"],
                      "quality_gates_recomputed": bool(result)}))
    if result:
        render(result)


def render(result):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cats = tuple(result["categories"])
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    x = np.arange(len(cats))
    for j, name in enumerate(ARMS):
        bars = ax.bar(x + (j - 1.5) * .19, [result["categories"][c]["aupro_005"][name]["all"] for c in cats], .19, label=name)
        ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=3)
    ax.set_xticks(x, cats)
    ax.set_ylim(0, .9)
    ax.set_ylabel("Native AU-PRO@0.05")
    ax.set_title("R48 supplier x normal-tail mapping: " + ("PASS" if result["passed"] else "FAIL"))
    ax.legend(loc="lower left")
    fig.savefig(ROOT / "reports/figures/round15-tail-calibration.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closeout", action="store_true")
    args = parser.parse_args()
    closeout() if args.closeout else validate()
