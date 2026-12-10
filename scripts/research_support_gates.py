"""R61: replay first, then two preregistered support gates on cached public maps."""
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from modal_pca_native_fusion_report import decision
from server_selected_recipe import array, pack, selected

from inspector.utils.hashing import hash_file, hash_object

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"
CONFIG = "configs/experiments/modal/round61-support-gates-v1.json"
STUDY = STUDIES / "round61-support-gates"


def compose(base, pca, hm, tail, mode):
    # Invoke the frozen validator, including tail and geometry checks.
    hard = selected(base, pca, hm, tail)
    if mode == "hard":
        return hard
    if mode not in ("soft", "ungated"):
        raise ValueError("unregistered gate")
    gate = np.clip(base, 0, 1) if mode == "soft" else 1
    return base + .1 * (np.clip(pca - 1, 0, 3) + np.clip((hm - tail["q95"]) / tail["width"], 0, 10)) * gate


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate(task):
    import cv2
    from modal_pca_native_fusion import accumulators, finish
    from PIL import Image

    from inspector.models.base import postprocess_map

    cat, phase, identity, paths, cfg = task
    cv2.setNumThreads(2)
    target = STUDY / phase / (cat + ".json")
    if target.exists():
        old = read(target)
        if old["identity"] != identity:
            raise ValueError("cached study identity differs")
        return old
    parts = {f: pack(p) for f, p in paths.items()}
    reference = read(ROOT / "artifacts/modal/round16-reference/reference.json")["categories"][cat]
    rows = reference["public"]
    lookup = {f: {r["id"]: r for r in doc[cat]} for f, (_, _, doc) in parts.items()}
    assert all(list(v) == [r["id"] for r in rows] for v in lookup.values())
    normal = read(STUDIES / "round23-head-pack/staging" / cat / "index.json")
    assert normal["deployment_seed"] == 0
    entries = {r["id"]: r for r in read(STUDIES / "round3-eight/launch.json")["payload"]["manifests"][cat]["entries"]}
    modes = ("hard",) if phase == "replay" else tuple(cfg["candidates"])
    names = [m + "_" + dtype for m in modes for dtype in (("f16",) if phase == "replay" else ("f32", "f16"))]
    acc = {n: accumulators(rows) for n in names}
    counts = {s: np.zeros(7, np.int64) for s in ("all", "regular", "shift")}
    for i, row in enumerate(rows):
        ident, size = row["id"], tuple(row["native"])
        entry = entries[ident]
        assert entry["split"] == "test_public"
        items = {f: lookup[f][ident] for f in parts}
        assert all(r["native"] == row["native"] and r["input_sha256"] == entry["sha256"] for r in items.values())
        values = {f: array(parts[f][0], items[f], f) for f in parts}
        if entry["mask"]:
            truth_path = ROOT / "data/raw/mvtec_ad2" / entry["mask"]
            assert hash_file(truth_path) == entry["mask_sha256"]
            with Image.open(truth_path) as image:
                truth = np.asarray(image.convert("L")) > 0
        else:
            truth = np.zeros((size[1], size[0]), bool)
        subsets = ("all", "regular" if ident.endswith("_regular.png") else "shift")
        for mode in modes:
            q = compose(values["base"], values["pca"], values["hm"], normal["tail"], mode)
            native = postprocess_map(q, input_size=size, native_size=size, sigma=0.)
            for dtype in (("f16",) if phase == "replay" else ("f32", "f16")):
                score = native.astype(np.float16).astype(np.float32) if dtype == "f16" else native
                assert np.isfinite(score).all()
                for subset in subsets:
                    acc[mode + "_" + dtype][subset].add(score, truth)
        binary = items["base"]["binary"]
        path = parts["base"][0] / binary["path"]
        assert hash_file(path) == binary["sha256"]
        with Image.open(path) as image:
            mask = np.asarray(image) > 0
        assert mask.shape == truth.shape
        alarm, label = bool(mask.any()), bool(row["label"])
        nums = np.array([np.sum(mask & truth), np.sum(mask & ~truth), np.sum(~mask & truth),
                         alarm and label, alarm and not label, not alarm and label, not alarm and not label], np.int64)
        for subset in subsets:
            counts[subset] += nums
        if i % 40 == 0:
            print(f"{cat}/{phase}: {i + 1}/{len(rows)}", flush=True)
    metrics = {n: finish(a) for n, a in acc.items()}
    mask_match = all(counts[s].tolist() == reference["mask_metrics"][s]["pixel_counts"] + reference["mask_metrics"][s]["image_counts"] for s in counts)
    proof = read(STUDIES / "full-deployment-public-quality.json")["categories"][cat]["aupro_005"]["actual_f16"]
    error = max(abs(metrics["hard_f16"][s] - proof[s]) for s in counts) if phase == "replay" else None
    quant = {m: max(abs(metrics[m + "_f16"][s] - metrics[m + "_f32"][s]) for s in counts) for m in modes} if phase != "replay" else {}
    result = {"identity": identity, "category": cat, "images": len(rows), "phase": phase, "aupro_005": metrics,
              "mask_sha_and_counts_match": mask_match, "replay_max_absolute_error": error, "quantization_errors": quant,
              "passed": mask_match and (error is None or error <= cfg["incumbent_replay_max_metric_error"]) and
                        all(e <= cfg["quantization_max_absolute_metric_error"] for e in quant.values())}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("replay", "candidates"))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    cfg = read(ROOT / CONFIG)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + CONFIG]))
    assert hash_file(STUDIES / "full-deployment-public-quality.json") == cfg["incumbent_proof_sha256"]
    paths = {f: str(ROOT / f"artifacts/modal/output-packs/round44-{f}-public-pack/extracted") for f in ("base", "pca", "hm")}
    pinned = {"config": hash_file(ROOT / CONFIG), "script": hash_file(__file__), "proof": cfg["incumbent_proof_sha256"],
              "packs": {f: hash_file(Path(p) / "index.json") for f, p in paths.items()},
              "tails": {c: hash_file(STUDIES / "round23-head-pack/staging" / c / "index.json") for c in cfg["categories"]},
              "reference": hash_file(ROOT / "artifacts/modal/round16-reference/reference.json"),
              "manifest": hash_file(STUDIES / "round3-eight/launch.json")}
    identity = hash_object(pinned)
    if args.phase == "candidates":
        replay = read(STUDY / "replay.json")
        assert replay["identity"] == identity and replay["passed"]
    tasks = [(c, args.phase, identity, paths, cfg) for c in cfg["categories"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        evaluated = list(pool.map(evaluate, tasks))
    rows = {r["category"]: r for r in evaluated}
    result = {"identity": identity, "phase": args.phase, "passed": all(r["passed"] for r in evaluated), "categories": rows,
              "pinned": pinned, "private_quality_evaluated": False, "private_gt_opened": 0, "web_submitted": False}
    if args.phase == "candidates":
        family = read(STUDIES / "round21-composition-family/result.json")
        historical_cfg = read(ROOT / "configs/experiments/modal/round21-composition-family-v1.json")
        verdicts = {}
        for mode in cfg["candidates"]:
            metrics = {c: r["aupro_005"][mode + "_f16"] for c, r in rows.items()}
            contrasts = {"incumbent": ({c: replay["categories"][c]["aupro_005"]["hard_f16"] for c in rows}, cfg["primary_decision"])}
            contrasts.update({n: ({c: family["categories"][c]["aupro_005"][n] for c in rows}, rule) for n, rule in historical_cfg["decisions"].items()})
            gates = {n: decision({"replay_passed": replay["passed"], "categories": {c: {"control": control[c], "candidate": metrics[c]} for c in rows}},
                                  {"categories": cfg["categories"], "decision": rule}) for n, (control, rule) in contrasts.items()}
            verdicts[mode] = {"gates": gates, "macro": float(np.mean([m["all"] for m in metrics.values()])),
                              "eligible_seed0": result["passed"] and all(g["passes_fusion_pilot"] for g in gates.values())}
        eligible = [m for m in cfg["candidates"] if verdicts[m]["eligible_seed0"]]
        winner = max(eligible, key=lambda m: verdicts[m]["macro"]) if eligible else None
        result.update(verdicts=verdicts, seed0_winner=winner, selected_for_deployment=False, seed_confirmation_required=bool(winner))
    STUDY.mkdir(parents=True, exist_ok=True)
    (STUDY / (args.phase + ".json")).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("categories", "pinned", "verdicts")}))


if __name__ == "__main__":
    main()
