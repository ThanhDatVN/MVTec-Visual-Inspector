"""Preregistered full-eight replay and finite CPU spatial refinement comparison."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from modal_pca_native_fusion_report import decision
from research_native_float32 import exact_postprocess_map as postprocess_map
from research_paired_aupro import PairedPRO
from server_selected_recipe import array, pack
from server_ungated_recipe import selected
from spatial_diffusion import refine, rgb_guidance

from inspector.utils.hashing import hash_file, hash_object

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"
STUDY = STUDIES / "round78-spatial-diffusion"
CONFIG = "configs/experiments/modal/round78-spatial-diffusion-v1.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parameters(cfg):
    return {k: cfg[k] for k in ("radius", "iterations", "alpha", "color_sigma")}


def preflight(cfg, policy):
    import cv2
    from PIL import Image

    path = STUDY / "preflight.json"
    if path.exists():
        result = read(path)
        assert result["policy"] == policy and result["passed"]
        return result
    cv2.setNumThreads(2)
    normals = read(STUDIES / "round60-native-mechanism/launch.json")["payload"]["normals"]
    records, started = [], time.perf_counter()
    for row in normals:
        assert row["split"] == "validation" and not row["label"] and row["mask"] is None
        original = ROOT / "data/raw/mvtec_ad2" / row["id"]
        assert hash_file(original) == row["sha256"]
        with Image.open(original) as image:
            rgb = np.asarray(image.convert("RGB"))
        shape = (max(1, rgb.shape[0]//4), max(1, rgb.shape[1]//4))
        guide = rgb_guidance(rgb, shape)
        score = np.random.default_rng(0).uniform(.5, 1.5, shape).astype(np.float32)
        checks = {}
        for mode in cfg["candidates"]:
            value = refine(score, mode, guide=guide, **parameters(cfg))
            constant = refine(np.full(shape, 3.25, np.float32), mode, guide=guide, **parameters(cfg))
            error = float(np.max(np.abs(constant-3.25)))
            assert error <= 1e-5 and value.dtype == np.float32 and np.isfinite(value).all()
            assert value.min() >= score.min()-1e-5 and value.max() <= score.max()+1e-5
            checks[mode] = {"constant_max_absolute_error": error, "range_preserved": True, "finite": True}
        records.append({"id": row["id"], "input_sha256": row["sha256"], "shape": list(shape), "checks": checks})
    result = {"passed": True, "policy": policy, "normal_originals": 8, "records": records, "seconds": time.perf_counter()-started,
              "hyperparameters_fitted": 0, "public_rgb_opened": 0, "private_rgb_opened": 0}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(result, indent=2)+"\n").encode())
    return result


def evaluate(task):
    import cv2
    from PIL import Image

    cat, phase, cfg, identity = task
    cv2.setNumThreads(2)
    target = STUDY / phase / (cat+".json")
    if target.exists():
        old = read(target)
        assert old["identity"] == identity and old["passed"]
        return old
    parts = {f: pack(ROOT / f"artifacts/modal/output-packs/round44-{f}-public-pack/extracted") for f in ("base", "pca", "hm")}
    lookups = {f: {r["id"]: r for r in doc[cat]} for f, (_, _, doc) in parts.items()}
    reference = read(ROOT / "artifacts/modal/round16-reference/reference.json")["categories"][cat]
    rows = reference["public"]
    assert all(list(a) == [r["id"] for r in rows] for a in lookups.values())
    entries = {r["id"]: r for r in read(STUDIES / "round3-eight/launch.json")["payload"]["manifests"][cat]["entries"]}
    tail = read(STUDIES / "round23-head-pack/staging" / cat / "index.json")["tail"]
    names = ["incumbent_f16"]+([mode+"_"+dtype for mode in cfg["candidates"] for dtype in ("f32", "f16")] if phase == "candidates" else [])
    accumulator = PairedPRO(names, rows)
    counts = {s: np.zeros(7, np.int64) for s in ("all", "regular", "shift")}
    for i, row in enumerate(rows):
        ident, size = row["id"], tuple(row["native"])
        entry = entries[ident]
        assert entry["split"] == "test_public"
        if entry["mask"]:
            path = ROOT / "data/raw/mvtec_ad2" / entry["mask"]
            assert hash_file(path) == entry["mask_sha256"]
            with Image.open(path) as image:
                truth = np.asarray(image.convert("L")) > 0
        else:
            truth = np.zeros((size[1], size[0]), bool)
        values = {f: array(parts[f][0], lookups[f][ident], f) for f in parts}
        assert all(a[ident]["native"] == row["native"] and a[ident]["input_sha256"] == entry["sha256"] for a in lookups.values())
        incumbent = selected(values["base"], values["pca"], values["hm"], tail)
        accumulator.prepare(truth, ident.endswith("_regular.png"))
        native = postprocess_map(incumbent, input_size=size, native_size=size, sigma=0.)
        accumulator.add("incumbent_f16", native.astype(np.float16).astype(np.float32))
        if phase == "candidates":
            path = ROOT / "data/raw/mvtec_ad2" / ident
            assert hash_file(path) == entry["sha256"]
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            assert rgb.shape[:2] == (size[1], size[0])
            guide = rgb_guidance(rgb, incumbent.shape)
            for mode in cfg["candidates"]:
                value = refine(incumbent, mode, guide=guide, **parameters(cfg))
                native = postprocess_map(value, input_size=size, native_size=size, sigma=0.)
                accumulator.add(mode+"_f32", native)
                accumulator.add(mode+"_f16", native.astype(np.float16).astype(np.float32))
        binary = lookups["base"][ident]["binary"]
        path = parts["base"][0] / binary["path"]
        assert hash_file(path) == binary["sha256"]
        with Image.open(path) as image:
            mask = np.asarray(image) > 0
        assert mask.shape == truth.shape
        alarm, label = bool(mask.any()), bool(row["label"])
        nums = np.array([np.sum(mask & truth), np.sum(mask & ~truth), np.sum(~mask & truth), alarm and label,
                         alarm and not label, not alarm and label, not alarm and not label], np.int64)
        for subset in ("all", "regular" if ident.endswith("_regular.png") else "shift"):
            counts[subset] += nums
        if i % 40 == 0:
            print(f"{cat}/R78-{phase}: {i+1}/{len(rows)}", flush=True)
    metrics = accumulator.finish()
    proof = read(STUDIES / "round61-support-gates/candidates.json")["categories"][cat]["aupro_005"]["ungated_f16"]
    error = max(abs(metrics["incumbent_f16"][s]-proof[s]) for s in proof)
    masks_match = all(counts[s].tolist() == reference["mask_metrics"][s]["pixel_counts"]+reference["mask_metrics"][s]["image_counts"] for s in counts)
    quant = {mode: max(abs(metrics[mode+"_f32"][s]-metrics[mode+"_f16"][s]) for s in counts) for mode in cfg["candidates"]} if phase == "candidates" else {}
    result = {"identity": identity, "category": cat, "phase": phase, "images": len(rows), "aupro_005": metrics,
              "incumbent_replay_max_absolute_error": error, "mask_sha_and_counts_match": masks_match, "quantization_errors": quant,
              "passed": masks_match and error <= cfg["incumbent_replay_metric_tolerance"] and all(v <= cfg["quantization_metric_tolerance"] for v in quant.values())}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((json.dumps(result, indent=2)+"\n").encode())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("replay", "candidates"))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    cfg = read(ROOT / CONFIG)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:"+CONFIG]))
    reference = read(ROOT / "artifacts/modal/round16-reference/reference.json")
    manifests = read(STUDIES / "round3-eight/launch.json")["payload"]["manifests"]
    selected_rows = []
    for cat in cfg["categories"]:
        entries = {r["id"]: r for r in manifests[cat]["entries"]}
        selected_rows.extend(entries[r["id"]] for r in reference["categories"][cat]["public"])
    assert len(selected_rows) == 1084 and all(r["split"] == "test_public" for r in selected_rows)
    normals = read(STUDIES / "round60-native-mechanism/launch.json")["payload"]["normals"]
    pinned = {"config": hash_file(ROOT / CONFIG), "evaluator": hash_file(__file__), "operator": hash_file(ROOT / "scripts/spatial_diffusion.py"),
              "metric": hash_file(ROOT / "scripts/research_paired_aupro.py"), "storage_adapter": hash_file(ROOT / "scripts/research_native_float32.py"),
              "reference": hash_file(ROOT / "artifacts/modal/round16-reference/reference.json"), "rgb_manifest": hash_object(selected_rows),
              "normal_manifest": hash_object(normals), "incumbent": hash_file(STUDIES / "round61-support-gates/candidates.json"),
              "packs": {f: hash_file(ROOT / f"artifacts/modal/output-packs/round44-{f}-public-pack/extracted/index.json") for f in ("base", "pca", "hm")},
              "tails": {c: hash_file(STUDIES / "round23-head-pack/staging" / c / "index.json") for c in cfg["categories"]}}
    identity = hash_object(pinned)
    assert preflight(cfg, identity)["passed"]
    if args.phase == "candidates":
        replay = read(STUDY / "replay.json")
        assert replay["passed"] and replay["identity"] == identity
        assert all((ROOT / "data/raw/mvtec_ad2" / r["id"]).is_file() for r in selected_rows)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = {r["category"]: r for r in pool.map(evaluate, [(c, args.phase, cfg, identity) for c in cfg["categories"]])}
    result = {"passed": all(r["passed"] for r in rows.values()), "identity": identity, "pinned": pinned, "phase": args.phase,
              "categories": rows, "private_eligible": False, "private_quality_evaluated": False, "web_submitted": False}
    if args.phase == "candidates":
        historical = read(STUDIES / "round21-composition-family/result.json")
        historical_cfg = read(ROOT / "configs/experiments/modal/round21-composition-family-v1.json")
        verdicts = {}
        for mode in cfg["candidates"]:
            metrics = {c: r["aupro_005"][mode+"_f16"] for c, r in rows.items()}
            contrasts = {"incumbent": ({c: r["aupro_005"]["incumbent_f16"] for c, r in rows.items()}, cfg["primary_decision"])}
            contrasts.update({n: ({c: historical["categories"][c]["aupro_005"][n] for c in rows}, rule) for n, rule in historical_cfg["decisions"].items()})
            if mode == "rgb":
                contrasts["guided_added_benefit"] = ({c: r["aupro_005"]["uniform_f16"] for c, r in rows.items()}, cfg["guided_added_benefit_decision"])
            gates = {n: decision({"replay_passed": result["passed"], "categories": {c: {"control": control[c], "candidate": metrics[c]} for c in rows}},
                                  {"categories": cfg["categories"], "decision": rule}) for n, (control, rule) in contrasts.items()}
            verdicts[mode] = {"gates": gates, "macro": float(np.mean([m["all"] for m in metrics.values()])),
                              "eligible_seed0": result["passed"] and all(g["passes_fusion_pilot"] for g in gates.values())}
        eligible = [m for m, v in verdicts.items() if v["eligible_seed0"]]
        winner = max(eligible, key=lambda m: (verdicts[m]["macro"], -cfg["candidates"].index(m))) if eligible else None
        result.update(verdicts=verdicts, seed0_winner=winner, seed_confirmation_required=bool(winner), selected_for_deployment=False)
    STUDY.mkdir(parents=True, exist_ok=True)
    (STUDY / (args.phase+".json")).write_bytes((json.dumps(result, indent=2)+"\n").encode())
    print(json.dumps({k: v for k, v in result.items() if k not in ("pinned", "categories", "verdicts")}))


if __name__ == "__main__":
    main()
