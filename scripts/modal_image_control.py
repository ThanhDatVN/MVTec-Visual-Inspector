"""M00 image-decision control from the stored v6 mask components; no fit or GPU.

This is the maximum of P95-normalized component maps underlying v5/v6 masks, not
the learned-head probability map. It is a new, explicitly calibrated image control.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from ad2_e14_capture_conditions import parse
from ad2_e21_fusion import fuse, load, p95

from inspector.metrics.ranking import roc_auc
from inspector.postproc.thresholds import from_validation_fpr


def main() -> None:
    cv2.setNumThreads(4)
    registry = Path("reports/runs")
    selected = {}
    for path in registry.glob("*/spec.json"):
        spec = json.loads(path.read_text())
        hp, dataset = spec["model"]["hparams"], spec["dataset"]
        if dataset.get("layout") != "mvtec_ad2" or spec["seed"] != 0:
            continue
        kind = None
        if (spec["model"]["name"] == "tiled_knn" and hp.get("backbone") == "vit_huge_plus_patch16_dinov3"
                and hp.get("scale") == .625):
            kind = "dino"
        if (spec["model"]["name"] == "patchcore" and spec["transform"].get("long_side") == 1280
                and hp.get("layers") == ["layer2", "layer3"] and hp.get("bank_size") == 10000
                and not hp.get("bank_exposures") and not hp.get("bank_relight")
                and spec["transform"].get("normalize") == "imagenet"):
            kind = "wrn"
        if kind:
            key = (dataset["category"], kind)
            if key in selected:
                raise ValueError(f"ambiguous cached control: {key}")
            selected[key] = path.parent
    rows, predictions, provenance = [], {}, {}
    for cat in sorted({key[0] for key in selected}):
        pairs = [load(selected[(cat, kind)], "data/raw/mvtec_ad2") for kind in ("dino", "wrn")]
        sigmas = [p[0]["evaluation"]["smoothing_sigma"] for p in pairs]
        norms = [p95(p[1], sigma) for p, sigma in zip(pairs, sigmas)]
        val = fuse([p[1] for p in pairs], sigmas, list(zip([0., 0.], norms)), "max")
        test = fuse([p[2] for p in pairs], sigmas, list(zip([0., 0.], norms)), "max")
        threshold = from_validation_fpr(val.scores, target_fpr=.01, policy="relax")
        records = [{"id": identity, "label": int(label)} for identity, label in zip(test.ids, test.labels)]
        labels, conditions, clusters, _ = parse(records)
        decisions = test.scores > threshold.value
        for condition in ("all", "regular", "overexposed", "underexposed", "shift"):
            keep = np.ones(len(labels), bool) if condition == "all" else conditions == condition
            y, decision = labels[keep], decisions[keep]
            fp, tn = int(np.sum(decision & (y == 0))), int(np.sum(~decision & (y == 0)))
            tp, fn = int(np.sum(decision & (y == 1))), int(np.sum(~decision & (y == 1)))
            rows.append({"category": cat, "condition": condition, "image_auroc": roc_auc(y, test.scores[keep]),
                         "fp": fp, "tn": tn, "tp": tp, "fn": fn, "fpr": fp / max(1, fp + tn),
                         "recall": tp / max(1, tp + fn), "threshold": threshold.value,
                         "calibration_count": len(val), "calibration": threshold.params})
        provenance[cat] = {"run_ids": [selected[(cat, k)].name for k in ("dino", "wrn")], "p95": norms}
        predictions[cat] = [{"id": i, "label": int(y), "cluster": str(g), "condition": str(c),
                             "score": float(s)} for i, y, g, c, s in zip(
                                 test.ids, labels, clusters, conditions, test.scores)]
        print(json.dumps(rows[-5]), flush=True)
    out = Path("reports/studies/modal/image-control.json")
    out.write_text(json.dumps({"role": "development_already_used", "seed": 0, "rows": rows,
                               "provenance": provenance, "predictions": predictions}, indent=2, default=str))


if __name__ == "__main__":
    main()
