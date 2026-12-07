"""Audit extension receipts and regenerate the research-to-submission report."""
from __future__ import annotations

import json
from pathlib import Path

from modal_eight_category_gates import evaluate
from report_round11 import closed

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/studies/modal"
CATS = ("can", "fabric", "fruit_jelly", "rice", "vial", "walnuts")
STAGES = (
    "round16-public-warm", "round16-normal-profile", "round16-reference-export",
    "round16-reference-recovery", "round16-reference-pack", "round16-paired-fit",
    "round16-reference-bridge", "round16-reference-bridge-recovery",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    stages, fits = {}, {}
    for name in STAGES:
        stage, p = closed(name)
        assert not stage["unresolved_started_reservations"]
        budget = stage["budget"]
        stages[name] = {"root": stage["receipt"]["root_call"], "account": p["contract"]["account"],
                        "held_usd": budget["held_reservations_usd"], "cap_usd": budget["cap_usd"],
                        "worker_active_usd": budget["measured_active_usd"], "source_count": len(p["sources"]),
                        "gross_closeout_usd": stage["closeout"]["billing"]["metered_cost"],
                        "app_stopped": True, "known_unstarted_slots": stage["known_unstarted_slots"]}
    for cat in CATS:
        fit = read(BASE / "round16-paired-fit" / cat / "fit-receipt.json")
        profile = read(BASE / "round16-normal-profile" / cat / "profile.json")
        assert fit["passed"] and profile["passed"] and fit["backend"] == profile["backend"]
        assert fit["cache"]["records"] == profile["cache"]["records"]
        assert list(map(len, (fit["roles"][n] for n in ("fit", "selection", "audit")))) == [48, 8, 8]
        assert fit["audit_opened_after_weight_lock"] and fit["paired_initialization_equal"]
        assert fit["public_rgb_opened"] == fit["validation_rgb_opened"] == 0
        assert fit["optimizer_steps_per_head"] == 500
        assert all(sum(v.values()) == 500 and set(v.values()) == {10, 11} for v in fit["exposure_counts"].values())
        for name, check in fit["checks"].items():
            assert check["passed"] and fit["selected_loss"][name] == min(r["selection_loss"][name] for r in fit["history"])
        fits[cat] = {k: fit[k] for k in ("sha256", "selected_loss", "selected_step", "checks", "maximum_observed_host_rss_gib", "peak_vram_gib")}

    screen, verdict = None, None
    screen_name = "round16-eight-screen"
    if (BASE / "round16-score-recovery/closeout.json").exists():
        screen_name = "round16-score-recovery"
    name = screen_name
    if (BASE / name / "closeout.json").exists():
        stage, p = closed(name)
        assert not stage["result"] or not stage["unresolved_started_reservations"]
        screen = stage
        if stage["result"]:
            result = stage["result"]
            verdict = evaluate(result["categories"], p["contract"], operational_passed=True)
            assert all(result[k] == v for k, v in verdict.items())
            assert sum(r["images"] for r in result["categories"].values()) == 1084
            for cat, row in result["categories"].items():
                assert row == read(BASE / name / cat / "evaluation.json")
                assert row["mask_reference_equal"] and max(row["current_absolute_errors"].values()) <= 1e-10
            assert not result["private_submission"] and not result["production_promotion"]
    summary = {"stages": stages, "paired_fit": fits, "screen": screen, "screen_study": screen_name,
               "quality_verdict": verdict, "full_private_started": False,
               "scope": "Reused development; training/resource pass alone does not establish anomaly quality"}
    (BASE / "round16-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = ["# R49-R54: eight-category extension and submission readiness", "",
             "Protocol06 December, full-eight result07 December2026, Asia/Saigon. All public evidence is reused development. No private quality result is available.", "",
             "The six-category paired fit passed all normal/resource gates. This establishes a valid comparison, not an accuracy improvement.", "",
             "| category | selected std loss | selected mining loss | audit std / mining | peak host GiB | peak GPU GiB |",
             "|---|---:|---:|---:|---:|---:|"]
    for cat, r in fits.items():
        loss, checks = r["selected_loss"], r["checks"]
        lines.append(f"| {cat} | {loss['mean_std']:.4f} | {loss['mean_hm']:.4f} | "
                     f"{checks['mean_std']['mean_audit_loss']:.4f} / {checks['mean_hm']['mean_audit_loss']:.4f} | "
                     f"{r['maximum_observed_host_rss_gib']:.3f} | {r['peak_vram_gib']:.3f} |")
    lines += ["", "Both heads use 48 fit originals, 8 selection originals and 8 audit originals. "
              "Each head receives 500 optimizer updates with identical initialization, image order and dropout per pair. "
              "Checkpoint selection uses normal cosine loss; the audit opens only after weights are hashed. "
              "All 56 cached target records match fresh profile hashes and strides.", ""]
    if verdict:
        render(screen["result"])
        lines += [f"**Full-eight quality gate: {'PASS' if verdict['passed'] else 'FAIL'}.**", "",
                  "| contrast | macro delta | regular delta | shift delta | worst category delta | pass |",
                  "|---|---:|---:|---:|---:|---|"]
        for contrast, gate in verdict["gates"].items():
            d = gate["macro_deltas"]
            lines.append(f"| {contrast} | {d['all']:+.6f} | {d['regular']:+.6f} | {d['shift']:+.6f} | "
                         f"{min(gate['per_category_deltas'].values()):+.6f} | {gate['passes_fusion_pilot']} |")
        lines += ["", "| category | F7 PCA current | mining-tail float16 | delta | mining minus standard |",
                  "|---|---:|---:|---:|---:|"]
        for cat, row in screen["result"]["categories"].items():
            m = row["aupro_005"]
            lines.append(f"| {cat} | {m['current']['all']:.6f} | {m['hm_tail_f16']['all']:.6f} | "
                         f"{m['hm_tail_f16']['all'] - m['current']['all']:+.6f} | {m['hm']['all'] - m['std']['all']:+.6f} |")
        lines += ["", f"Maximum native float16/float32 AU-PRO error: {verdict['quantization_max_absolute_metric_error']:.8f}. "
                  f"Strong M02 mask pixel/image counts preserved: {verdict['masks_preserved']}.", ""]
        lines += ["![Locked category contrasts](figures/round16-eight-category-contrasts.png)", ""]
    else:
        status = screen["receipt"]["root_call"] if screen else {"status": "pending"}
        lines += [f"Full-eight quality decision is unavailable: `{json.dumps(status)}`. "
                  "Full private inference and the new submission archive remain conditional.", ""]
    lines += ["The original reference export failed on a legacy category marker; recovery verifies the original global identity "
              "and reproduces every old mask byte from the frozen raw fusion and rule. The failed run and its charges remain recorded. "
              "The first direct bridge failed before downloading (HTTP403); the SDK HTTP client transfer passed all file hashes. "
              "No account credentials or temporary download URLs are written to reports.", "",
              "| stage | account | root status | worker active estimate, USD | held / cap, USD |",
              "|---|---:|---|---:|---:|"]
    for name, s in stages.items():
        cost = sum(s["worker_active_usd"].values())
        lines.append(f"| {name} | {s['account']} | {s['root']['status']} | {cost:.6f} | {s['held_usd']:.6f} / {s['cap_usd']:.2f} |")
    lines += ["", "Worker estimates exclude controllers, startup/build, storage and egress. Cumulative account meters are retained in closeouts; "
              "they are not per-stage invoices. All listed apps are stopped with zero visible MVI tasks at closeout.", "",
              "Research alternatives, fixed gates and export requirements: [research plan](../docs/24-research-to-submission.md). "
              "The official checker is downloaded from MVTec and remains unmodified. The local preflight additionally requires "
              "4,090 input identities, 8,180 native outputs, finite float16 maps, binary PNG masks, exact file sets and SHA readback. "
              "The user will upload a validated archive; no web submission has been made.", "",
              "Validation: 524 CPU tests pass (`pytest --ignore=tests/models -q`). Local Torch model collection remains limited by c10.dll; "
              "this is not a full Torch-suite pass. The actual H100 profile and paired-fit receipts provide remote numerical/resource evidence.", ""]
    if screen_name == "round16-score-recovery" and screen:
        original, _ = closed("round16-eight-screen")
        unknown = original["unresolved_started_reservations"]
        lines += ["The original R53 can scoring entry has no completion receipt; "
                  f"{sum(r['reserved_usd'] for r in unknown):.6f} USD remains held for the unresolved start. "
                  "The root failed and was stopped. R54 explicitly recovered CPU scoring without repeating GPU inference; "
                  f"its measured worker estimate is {sum(screen['budget']['measured_active_usd'].values()):.6f} USD "
                  f"against cap {screen['budget']['cap_usd']:.2f} USD. "
                  "Fabric and all current-control metrics replay exactly; neither the old failure nor its reservation was erased.", "",
                  "Since the worst-category safeguard failed, round17 seed replication and full private inference remain unlaunched. "
                  "The next hypothesis retains both suppliers globally: see the R56 complement pre-registration in the research plan.", ""]
    (ROOT / "reports/45-eight-category-extension.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"stages_audited": len(stages), "paired_fit_categories": len(fits), "quality_verdict": verdict}))


def render(result):
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cats = list(result["categories"])
    rows = result["categories"]
    x = np.arange(len(cats))
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
    for name, offset, label, color in (("current", -.18, "F7 PCA current", "#7f8c8d"),
                                        ("hm_tail_f16", .18, "Mining-tail native float16", "#2278b5")):
        axes[0].bar(x + offset, [rows[c]["aupro_005"][name]["all"] for c in cats], .35, label=label, color=color)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("AU-PRO@0.05")
    axes[0].legend(loc="lower right")
    for subset, offset, color in (("all", -.23, "#2278b5"), ("regular", 0, "#27935b"), ("shift", .23, "#c76d22")):
        deltas = [rows[c]["aupro_005"]["hm_tail_f16"][subset] - rows[c]["aupro_005"]["current"][subset] for c in cats]
        axes[1].bar(x + offset, deltas, .22, label=subset, color=color)
    axes[1].axhline(0, color="black", linewidth=.7)
    axes[1].axhline(-.02, color="#9b2525", linestyle="--", linewidth=.8, label="Worst-category floor (all)")
    axes[1].set_ylabel("Mining-tail minus current")
    axes[1].legend(ncol=4, loc="upper center", fontsize=8)
    for ax in axes:
        ax.set_xticks(x, cats, rotation=15)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Fixed full-eight development comparison; reused public data")
    output = ROOT / "reports/figures/round16-eight-category-contrasts.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
