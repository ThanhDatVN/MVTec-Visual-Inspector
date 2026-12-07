"""Native float16 public replay of actual restored outputs before final private fusion/export."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from modal_pca_native_fusion_report import decision
from server_selected_recipe import array, pack, selected

from inspector.utils.hashing import hash_file, hash_object

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def evaluate_category(task):
    import cv2
    from modal_pca_native_fusion import accumulators, finish
    from PIL import Image

    from inspector.models.base import postprocess_map

    cat, paths, identity = task
    cv2.setNumThreads(4)
    cache = ROOT / "artifacts/private-export/public-quality" / (cat + ".json")
    if cache.exists():
        old = json.loads(cache.read_text())
        if old["identity"] == identity:
            return old
    parts = {f: pack(path) for f, path in paths.items()}
    reference = json.loads((ROOT / "artifacts/modal/round16-reference/reference.json").read_text())["categories"][cat]
    rows = reference["public"]
    lookups = {f: {r["id"]: r for r in doc[cat]} for f, (_, _, doc) in parts.items()}
    assert all(list(v) == [r["id"] for r in rows] for v in lookups.values())
    normal = json.loads((STUDIES / "round23-head-pack/staging" / cat / "index.json").read_text())
    assert normal["deployment_seed"] == 0
    tail = normal["tail"]
    manifest = json.loads((STUDIES / "round3-eight/launch.json").read_text())["payload"]["manifests"][cat]
    entries = {r["id"]: r for r in manifest["entries"]}
    accum = {name: accumulators(rows) for name in ("canonical_f32", "canonical_f16", "actual_f32", "actual_f16")}
    counts = {s: np.zeros(7, np.int64) for s in ("all", "regular", "shift")}
    for i, row in enumerate(rows):
        ident, size = row["id"], tuple(row["native"])
        items = {f: lookups[f][ident] for f in parts}
        assert all(r["native"] == row["native"] and r["input_sha256"] == entries[ident]["sha256"] for r in items.values())
        base = array(parts["base"][0], items["base"], "base")
        original = array(parts["base"][0], items["base"], "original_base")
        pca = array(parts["pca"][0], items["pca"], "pca")
        hm = array(parts["hm"][0], items["hm"], "hm")
        maps = {"canonical": selected(original, pca, hm, tail), "actual": selected(base, pca, hm, tail)}
        entry = entries[ident]
        if entry["mask"]:
            truth_path = ROOT / "data/raw/mvtec_ad2" / entry["mask"]
            assert hash_file(truth_path) == entry["mask_sha256"]
            with Image.open(truth_path) as image:
                truth = np.asarray(image.convert("L")) > 0
        else:
            truth = np.zeros((size[1], size[0]), bool)
        members = ("all", "regular" if ident.endswith("_regular.png") else "shift")
        for name, value in maps.items():
            native = postprocess_map(value, input_size=size, native_size=size, sigma=0.)
            quantized = native.astype(np.float16).astype(np.float32)
            assert np.isfinite(quantized).all()
            for subset in members:
                accum[name + "_f32"][subset].add(native, truth)
                accum[name + "_f16"][subset].add(quantized, truth)
        binary = items["base"]["binary"]
        path = parts["base"][0] / binary["path"]
        assert hash_file(path) == binary["sha256"]
        with Image.open(path) as image:
            mask = np.asarray(image) > 0
        assert mask.shape == truth.shape
        alarm, label = bool(mask.any()), bool(row["label"])
        numbers = np.array([np.sum(mask & truth), np.sum(mask & ~truth), np.sum(~mask & truth),
                            alarm and label, alarm and not label, not alarm and label, not alarm and not label], np.int64)
        for subset in members:
            counts[subset] += numbers
        if i % 40 == 0:
            print(f"{cat}: actual/canonical native F16 public {i + 1}/{len(rows)}", flush=True)
    metrics = {n: finish(a) for n, a in accum.items()}
    previous = json.loads((STUDIES / "round21-composition-family/result.json").read_text())["categories"][cat]["aupro_005"]
    canonical_error = max(abs(metrics["canonical_f16"][s] - previous["add10_f16"][s]) for s in counts)
    actual_error = max(abs(metrics["actual_f16"][s] - previous["add10_f16"][s]) for s in counts)
    quantization_error = max(abs(metrics["actual_f16"][s] - metrics["actual_f32"][s]) for s in counts)
    mask_match = all(counts[s].tolist() == reference["mask_metrics"][s]["pixel_counts"] + reference["mask_metrics"][s]["image_counts"] for s in counts)
    result = {"identity": identity, "passed": canonical_error <= 1e-10 and actual_error <= .003 and quantization_error <= .003 and mask_match,
              "category": cat, "images": len(rows), "aupro_005": metrics, "canonical_metric_max_absolute_error": canonical_error,
              "actual_metric_max_absolute_error": actual_error, "quantization_metric_max_absolute_error": quantization_error,
              "strong_mask_counts_equal": mask_match, "counts": {s: v.tolist() for s, v in counts.items()}}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    from modal_stage_audit import closed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    assert args.workers in (1, 2)
    source_names = {"base": "round48-proxy-public", "pca": "round30-pca-shadow", "hm": "round30-mining-shadow"}
    paths, sources, archives = {}, {}, {}
    for field, study in source_names.items():
        stage, source = closed(study)
        assert stage["result"]["passed"] and stage["result"]["images"] == 1084
        pack_name = f"round44-{field}-public-pack"
        report = json.loads((STUDIES / pack_name / "result.json").read_text())
        assert report["passed"] and report["model_identity"] == source["model_identity"]
        path = ROOT / "artifacts/modal/output-packs" / pack_name / "extracted"
        assert hash_file(path / "index.json") == report["archive"]["index_sha256"]
        sources[field], paths[field], archives[field] = source["model_identity"], str(path), report["archive"]
    seed, _ = closed("round26-seed-score-recovery")
    assert seed["result"]["passed"]
    family = json.loads((STUDIES / "round21-composition-family/result.json").read_text())
    cfg = json.loads((ROOT / "configs/experiments/modal/round21-composition-family-v1.json").read_text())
    source_sha = {n: hash_file(ROOT / "scripts" / n) for n in ("server_public_quality.py", "server_selected_recipe.py", "modal_stage_audit.py")}
    tails = {c: hash_file(STUDIES / "round23-head-pack/staging" / c / "index.json") for c in cfg["categories"]}
    identity = hash_object({"sources": sources, "archives": archives, "code": source_sha, "tails": tails})
    tasks = [(c, paths, identity) for c in cfg["categories"]]
    if args.workers == 1:
        evaluated = [evaluate_category(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            evaluated = list(pool.map(evaluate_category, tasks))
    rows = {r["category"]: r for r in evaluated}
    gates = {}
    for control, rule in cfg["decisions"].items():
        pairs = {c: {"control": family["categories"][c]["aupro_005"][control], "candidate": rows[c]["aupro_005"]["actual_f16"]} for c in rows}
        gates[control] = decision({"replay_passed": True, "categories": pairs}, {"categories": cfg["categories"], "decision": rule})
    result = {"passed": all(r["passed"] for r in evaluated) and all(g["passes_fusion_pilot"] for g in gates.values()),
              "identity": identity, "categories": rows, "gates": gates, "model_identities": sources, "archives": archives,
              "source_sha256": source_sha, "normal_tail_sha256": tails, "deployment_seed": 0, "selected_recipe": {"operation": "sum", "tail_clip": 10},
              "macro_selected_native_f16": float(np.mean([r["aupro_005"]["actual_f16"]["all"] for r in evaluated])),
              "private_gt_opened": 0, "private_quality_evaluated": False, "web_submitted": False}
    path = STUDIES / "full-deployment-public-quality.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("categories", "archives", "gates")}))


if __name__ == "__main__":
    main()
