"""One preregistered conditional additive supplier test; all computation stays local."""
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from modal_pca_native_fusion_report import decision
from research_native_float32 import exact_postprocess_map as postprocess_map
from research_paired_aupro import PairedPRO
from server_selected_recipe import array, pack
from server_ungated_recipe import selected

from inspector.utils.hashing import hash_file, hash_object

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"
STUDY = STUDIES / "round73-additive-native"
CONFIG = "configs/experiments/modal/round73-additive-native-v1.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate(task):
    import cv2
    from PIL import Image

    cat, arm, cfg, identity, extracted = task
    cv2.setNumThreads(2)
    target = STUDY / "categories" / (cat + ".json")
    if target.exists():
        old = read(target)
        assert old["identity"] == identity
        return old
    parts = {f: pack(ROOT / f"artifacts/modal/output-packs/round44-{f}-public-pack/extracted") for f in ("base", "pca", "hm")}
    lookups = {f: {r["id"]: r for r in doc[cat]} for f, (_, _, doc) in parts.items()}
    rows = read(ROOT / "artifacts/modal/round16-reference/reference.json")["categories"][cat]["public"]
    queries = read(Path(extracted) / "index.json")["categories"][cat]
    assert all(list(a) == [r["id"] for r in rows] for a in lookups.values())
    assert [r["id"] for r in queries] == [r["id"] for r in rows]
    entries = {r["id"]: r for r in read(STUDIES / "round3-eight/launch.json")["payload"]["manifests"][cat]["entries"]}
    tail = read(STUDIES / "round23-head-pack/staging" / cat / "index.json")["tail"]
    accumulator = PairedPRO(("incumbent_f16", "additive_f32", "additive_f16"), rows)
    for i, row in enumerate(rows):
        ident, size = row["id"], tuple(row["native"])
        entry = entries[ident]
        assert entry["split"] == "test_public"
        if entry["mask"]:
            truth_path = ROOT / "data/raw/mvtec_ad2" / entry["mask"]
            assert hash_file(truth_path) == entry["mask_sha256"]
            with Image.open(truth_path) as image:
                truth = np.asarray(image.convert("L")) > 0
        else:
            truth = np.zeros((size[1], size[0]), bool)
        values = {f: array(parts[f][0], lookups[f][ident], f) for f in parts}
        assert all(r[ident]["native"] == row["native"] and r[ident]["input_sha256"] == entry["sha256"] for r in lookups.values())
        query = queries[i]
        path = Path(extracted) / query["path"]
        assert query["native"] == row["native"] and query["input_sha256"] == entry["sha256"] and hash_file(path) == query["sha256"]
        with np.load(path, allow_pickle=False) as z:
            q = z[arm].copy()
        assert q.dtype == np.float32 and q.shape == values["base"].shape and np.isfinite(q).all()
        incumbent = selected(values["base"], values["pca"], values["hm"], tail)
        additive = incumbent + np.float32(cfg["supplier_weight"]) * np.clip(q-1, 0, cfg["supplier_clip"])
        accumulator.prepare(truth, ident.endswith("_regular.png"))
        native = postprocess_map(incumbent, input_size=size, native_size=size, sigma=0.)
        accumulator.add("incumbent_f16", native.astype(np.float16).astype(np.float32))
        native = postprocess_map(additive, input_size=size, native_size=size, sigma=0.)
        accumulator.add("additive_f32", native)
        accumulator.add("additive_f16", native.astype(np.float16).astype(np.float32))
        if i % 40 == 0:
            print(f"{cat}/R73-additive: {i+1}/{len(rows)}", flush=True)
    metrics = accumulator.finish()
    proof = read(STUDIES / "round61-support-gates/candidates.json")["categories"][cat]["aupro_005"]["ungated_f16"]
    replay = max(abs(metrics["incumbent_f16"][s]-proof[s]) for s in proof)
    result = {"identity": identity, "category": cat, "supplier": arm, "images": len(rows), "aupro_005": metrics,
              "incumbent_replay_max_absolute_error": replay, "passed": replay <= cfg["incumbent_replay_metric_tolerance"]}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extracted", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    cfg = read(ROOT / CONFIG)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + CONFIG]))
    parent = STUDIES / cfg["parent"]
    outcome = read(parent / "local-candidates.json")
    family = read(ROOT / "configs/experiments/modal/round66-matched-native-v1.json")
    assert cfg["tie_preference"] == family["tie_preference"]
    assert read(parent / "local-pack-readback.json")["passed"]
    assert outcome["evaluation_route"]["frozen_evaluator_sha256"] == hash_file(ROOT / "scripts/research_native_ablation.py")
    choices = {}
    for arm, row in outcome["choices"].items():
        gates = {n: g for n, g in row["gates"].items() if n == "component" or n.startswith("matched_")}
        qualifies = outcome["passed"] and row["quantization_error"] <= cfg["quantization_metric_tolerance"] and all(g["passes_fusion_pilot"] for g in gates.values())
        macro = float(np.mean([r["aupro_005"][arm + "_component_f16"]["all"] for r in outcome["categories"].values()]))
        choices[arm] = {"component_qualified": qualifies, "component_macro_f16": macro}
    eligible = [n for n, r in choices.items() if r["component_qualified"]]
    winner = max(eligible, key=lambda n: (choices[n]["component_macro_f16"], -cfg["tie_preference"].index(n))) if eligible else None
    pinned = {"config": hash_file(ROOT / CONFIG), "evaluator": hash_file(__file__), "metric": hash_file(ROOT / "scripts/research_paired_aupro.py"),
              "native_storage_adapter": hash_file(ROOT / "scripts/research_native_float32.py"),
              "parent_outcome": hash_file(parent / "local-candidates.json"), "parent_readback": hash_file(parent / "local-pack-readback.json"),
              "incumbent": hash_file(STUDIES / "round61-support-gates/candidates.json"),
              "packs": {f: hash_file(ROOT / f"artifacts/modal/output-packs/round44-{f}-public-pack/extracted/index.json") for f in ("base", "pca", "hm")},
              "tails": {c: hash_file(STUDIES / "round23-head-pack/staging" / c / "index.json") for c in family["categories"]}}
    index_path = args.extracted / "index.json"
    assert hash_file(index_path) == read(parent / "result.json")["archive"]["index_sha256"]
    assert read(index_path)["payload_identity"] == read(parent / "launch.json")["payload"]["identity"]
    pinned["query_index"] = hash_file(index_path)
    output = {"identity": hash_object(pinned), "pinned": pinned, "supplier_selection": choices, "selected_supplier": winner,
              "registration_commit": subprocess.check_output(["git", "log", "-1", "--format=%H", "--", CONFIG], text=True).strip(),
              "private_eligible": False, "new_gpu_inference": False, "private_quality_evaluated": False, "final_method_declared": False}
    if winner:
        tasks = [(c, winner, cfg, output["identity"], str(args.extracted)) for c in family["categories"]]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = {r["category"]: r for r in pool.map(evaluate, tasks)}
        passed = all(r["passed"] for r in rows.values())
        gates = {}
        for name, key, rule in (("incumbent", "incumbent_f16", "primary_decision"),
                                ("preserved_pca", winner + "_utility_f16", "preserved_pca_decision")):
            pairs = {c: {"candidate": r["aupro_005"]["additive_f16"],
                         "control": r["aupro_005"][key] if name == "incumbent" else outcome["categories"][c]["aupro_005"][key]} for c, r in rows.items()}
            gates[name] = decision({"replay_passed": passed, "categories": pairs}, {"categories": family["categories"], "decision": cfg[rule]})
        quant = max(abs(r["aupro_005"]["additive_f32"][s]-r["aupro_005"]["additive_f16"][s]) for r in rows.values() for s in ("all", "regular", "shift"))
        output.update(passed=passed, categories=rows, gates=gates, quantization_error=quant,
                      eligible_pilot=passed and quant <= cfg["quantization_metric_tolerance"] and all(g["passes_fusion_pilot"] for g in gates.values()))
    else:
        output.update(passed=True, eligible_pilot=False, status="not_opened_no_component_qualified_supplier")
    STUDY.mkdir(parents=True, exist_ok=True)
    (STUDY / "result.json").write_bytes((json.dumps(output, indent=2) + "\n").encode())
    print(json.dumps({k: v for k, v in output.items() if k not in ("pinned", "categories", "supplier_selection")}))


if __name__ == "__main__":
    main()
