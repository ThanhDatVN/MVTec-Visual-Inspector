"""Summarize the predeclared native7B mechanism screens, without anomaly quality."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from inspector.utils.hashing import hash_file

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "reports/studies/modal/round60-native-mechanism"


def ratio(a, b):
    return a / b if b > 1e-12 else None


def local_delta(row, layer):
    return row["layers"][layer]["support"]["local"]["cosine_mean"]


def locality(row, layer):
    support = row["layers"][layer]["support"]
    return ratio(support["local"]["cosine_mean"], support["off"]["cosine_mean"])


def summarize(result, cfg):
    assert result["passed"] and not result["partial"] and result["forwards"] == cfg["forward_upper_bound"]["total"]
    assert result["warm_repeat_max_absolute_error"] <= cfg["numerical_gates"]["repeat_max_absolute_error"]
    assert set(result["categories"]) == set(cfg["categories"])
    positional, detail, layers = {}, {}, {}
    for layer, basis in result["semantic_free"].items():
        assert basis["orthogonality_error"] <= cfg["numerical_gates"]["basis_orthogonality_max_absolute_error"]
        fraction = float(np.mean([r["projection_fraction"]["32"]["pooled"] for r in basis["heldout"]]))
        random = float(np.mean([r["projection_fraction"]["32"]["random"] for r in basis["heldout"]]))
        energy = float(np.median([r["layers"][layer]["local_delta_energy_retained"]["32"]
                                 for c in result["categories"].values() for r in c["native"] if r["size"] <= 8]))
        gain = ratio(fraction, random)
        positional[layer] = {"heldout_mean_variance_fraction": fraction, "matched_random_fraction": random,
                             "ratio_to_random": gain, "median_small_synthetic_energy_retained": energy,
                             "passes_screen": fraction >= .5 and gain is not None and gain >= 5 and energy >= .8}
    for cat, row in result["categories"].items():
        med = {s: float(np.median([local_delta(r, "39") for r in row["roi"] if r["scale"] == s and r["size"] <= 8])) for s in (1, 2)}
        gain = ratio(med[2], med[1])
        concentration = next(locality(r, "39") for r in row["roi"] if r["scale"] == 2 and r["size"] == 8)
        detail[cat] = {"roi1x_small_median_cosine_delta": med[1], "roi2x_small_median_cosine_delta": med[2],
                       "ratio_2x_to_1x": gain, "roi2x_size8_local_off_ratio": concentration,
                       "passes_screen": gain is not None and gain >= 1.5 and concentration is not None and concentration >= 2}
    for layer in map(str, cfg["layers_zero_based"][:-1]):
        per_cat = {}
        for cat, row in result["categories"].items():
            small = [r for r in row["native"] if r["size"] <= 8]
            shallow, deep = [float(np.median([local_delta(r, key) for r in small])) for key in (layer, "39")]
            gain = ratio(shallow, deep)
            conc = [locality(r, layer) for r in row["native"] if r["size"] == 8]
            concentration = float(np.median(conc)) if all(v is not None for v in conc) else None
            per_cat[cat] = {"median_small_cosine_delta": shallow, "layer39_median_small_cosine_delta": deep,
                            "ratio_to_layer39": gain, "size8_local_off_ratio": concentration,
                            "passes_screen": gain is not None and gain >= 1.5 and concentration is not None and concentration >= 2}
        layers[layer] = {"categories": per_cat, "categories_passing": sum(r["passes_screen"] for r in per_cat.values())}
        layers[layer]["passes_screen"] = layers[layer]["categories_passing"] >= 6
    return {"positional": positional, "roi_detail": detail, "layer_detail": layers,
            "opens_debiased_pca_ablation": all(positional[layer]["passes_screen"] for layer in ("38", "39")),
            "opens_matched_roi_ablation": sum(r["passes_screen"] for r in detail.values()) >= 6,
            "opens_directed_layer_ablation": any(r["passes_screen"] for r in layers.values()),
            "aggregation": "Positional: mean over five heldout geometries, median energy over all eight originals/two positions/three small sizes; both anchor layers must pass. Detail: paired category medians, at least six categories satisfy both sensitivity and locality. This operationalizes the registered screen conservatively.",
            "synthetic_only": True, "candidate_quality_measured": False, "private_eligible": False}


def main():
    result = json.loads((FOLDER / "result.json").read_text())
    launch = json.loads((FOLDER / "launch.json").read_text())
    final = json.loads((FOLDER / "final-billing-and-apps.json").read_text())
    assert final["root_call"]["status"] == "completed" and final["root_call"]["passed"] and all(final["source_checks"].values())
    summary = summarize(result, launch["payload"]["contract"])
    summary.update(result_sha256=hash_file(FOLDER / "result.json"), protocol_commit=launch["payload"]["protocol_commit"],
                   measured_active_usd=json.loads((FOLDER / "budget-ledger.json").read_text())["measured_active_usd"])
    (FOLDER / "mechanism-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# Native7B normal and synthetic mechanism probe", "", "08/12/2026, Asia/Saigon.", "",
             "213 forwards on the original native7B teacher: eight validation/good originals outside training, procedural inputs and fixed synthetic perturbations. No anomaly images, GT, training or private quality. These screens guide a further matched ablation; they do not establish an AU-PRO improvement.", "",
             "Repeat feature max absolute error: " + str(result["warm_repeat_max_absolute_error"]) + ". All pooled bases pass orthogonality≤1e-4.", "",
             "| Layer | Heldout procedural variance removed, rank32 | Random control | Synthetic energy retained | Screen |", "|---|---:|---:|---:|---|"]
    for layer, row in summary["positional"].items():
        lines.append(f"| {layer} | {row['heldout_mean_variance_fraction']:.4f} | {row['matched_random_fraction']:.4f} | {row['median_small_synthetic_energy_retained']:.4f} | {row['passes_screen']} |")
    lines += ["", "Semantic-free inputs do not isolate pure positional variance. The heldout/random controls test reproducibility; loss of synthetic energy can still reject the projection.", "",
              "| Category | ROI2x/ROI1x small perturbation response, layer39 | Size8 local/off | Pass |", "|---|---:|---:|---|"]
    for cat, row in summary["roi_detail"].items():
        gain, loc = row["ratio_2x_to_1x"], row["roi2x_size8_local_off_ratio"]
        lines.append(f"| {cat} | {gain if gain is not None else 'undefined'} | {loc if loc is not None else 'undefined'} | {row['passes_screen']} |")
    lines += ["", "| Shallower layer | Categories passing sensitivity and locality vs39 | Opens matched ablation |", "|---|---:|---|"]
    lines += [f"| {layer} | {r['categories_passing']}/8 | {r['passes_screen']} |" for layer, r in summary["layer_detail"].items()]
    lines += ["", f"Debiased PCA follow-up: **{summary['opens_debiased_pca_ablation']}**. Matched ROI follow-up: **{summary['opens_matched_roi_ablation']}**. Directed-layer follow-up: **{summary['opens_directed_layer_ablation']}**.", "",
              "One original per category and deterministic checkerboard probes are narrow mechanism evidence. They do not represent real defect variety or prove lighting robustness. Crop context drift and per-layer effective-rank diagnostics are retained in the full receipt. A positive screen requires preregistered normal calibration, matched capacity/compute, all-eight public safeguards and seed confirmation before another full submission.", "",
              "[Protocol](../docs/26-support-and-native-probes.md), [machine summary](studies/modal/round60-native-mechanism/mechanism-summary.json), [raw result](studies/modal/round60-native-mechanism/result.json).", ""]
    (ROOT / "reports/52-native-mechanism-probe.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k.startswith("opens_") or k == "measured_active_usd"}))


if __name__ == "__main__":
    main()
