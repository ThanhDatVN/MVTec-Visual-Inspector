"""Exact normal-proxy feasibility of uniform shrinkage in a fixed orthogonal basis."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def feasible_shrink(illumination, local, gate=0.8):
    # M = I - a UU^T, k = 2a-a^2. Orthogonality gives r(a)=1-k(1-r(1)).
    lower = (1 - gate) / (1 - illumination)
    upper = (1 - gate) / (1 - local)
    lo, hi = max(0.0, lower), min(1.0, upper)
    feasible = lo <= hi
    return {
        "k_required_by_illumination_min": lower,
        "k_allowed_by_local_max": upper,
        "jointly_feasible": feasible,
        "a_interval": [1 - math.sqrt(1 - lo), 1 - math.sqrt(1 - hi)] if feasible else None,
        "best_illumination_retained_at_local_gate": 1 - min(1.0, upper) * (1 - illumination),
    }


def main():
    study = ROOT / "reports/studies/modal/round7-nn-warm"
    rows = {}
    for cat in ("sheet_metal", "wallplugs"):
        normal = json.loads((study / cat / "normal.json").read_text())
        fit = json.loads((study / cat / "fit-receipt.json").read_text())
        assert fit["response_orthogonality_error"] < 1e-8
        d = normal["diagnostics"]
        illumination = d["mean_illumination_retained_energy"]
        local = d["mean_local_inside_retained_energy"]
        rows[cat] = {"full_projection_illumination_retained": illumination,
                     "full_projection_local_retained": local,
                     **feasible_shrink(illumination, local)}
    report = {
        "model": "Uniform soft shrink M=I-aUU^T, a in[0,1], same frozen R30b basis",
        "identity": "r(a)=1-(2a-a^2)*(1-r(1)); applies to averaged per-probe normalized energies",
        "gate": {"illumination_retained_max": 0.8, "local_retained_min": 0.8},
        "categories": rows,
        "both_categories_feasible": all(r["jointly_feasible"] for r in rows.values()),
        "scope": "Analytical normal proxy only; no new feature extraction, public queries or anomaly quality claim",
        "next_hypothesis": "Direction-specific nuisance/protected-local covariance selection; normal fit/holdout disjoint, raw NN reference unchanged. Not implemented or validated here",
    }
    path = ROOT / "reports/studies/modal/round7-shrink-feasibility.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
