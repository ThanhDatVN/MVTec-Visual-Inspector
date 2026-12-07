"""Replay-gated local scoring of the fixed nonlinear self/direct by replace/add family."""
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
STUDY = STUDIES / "round75-directed-public"
CONFIG = "configs/experiments/modal/round75-directed-public-v1.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate(task):
    import cv2
    from PIL import Image

    cat, cfg, identity, extracted = task
    cv2.setNumThreads(2)
    target = STUDY / "local-candidates" / (cat+".json")
    if target.exists():
        old = read(target)
        assert old["identity"] == identity
        return old
    parts = {f: pack(ROOT / f"artifacts/modal/output-packs/round44-{f}-public-pack/extracted") for f in ("base", "pca", "hm")}
    lookup = {f: {r["id"]: r for r in doc[cat]} for f, (_, _, doc) in parts.items()}
    rows = read(ROOT / "artifacts/modal/round16-reference/reference.json")["categories"][cat]["public"]
    query_rows = read(Path(extracted) / "index.json")["categories"][cat]
    assert all(list(v) == [r["id"] for r in rows] for v in lookup.values())
    assert [r["id"] for r in query_rows] == [r["id"] for r in rows]
    entries = {r["id"]: r for r in read(STUDIES / "round3-eight/launch.json")["payload"]["manifests"][cat]["entries"]}
    tail = read(STUDIES / "round23-head-pack/staging" / cat / "index.json")["tail"]
    names = ["incumbent_f16"]+[arm+"_"+kind+"_"+dtype for arm in cfg["arms"] for kind in ("component", *cfg["utility_modes"]) for dtype in ("f32", "f16")]
    accumulator = PairedPRO(names, rows)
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
        values = {f: array(parts[f][0], lookup[f][ident], f) for f in parts}
        assert all(v[ident]["native"] == row["native"] and v[ident]["input_sha256"] == entry["sha256"] for v in lookup.values())
        qrow = query_rows[i]
        path = Path(extracted) / qrow["path"]
        assert qrow["native"] == row["native"] and qrow["input_sha256"] == entry["sha256"] and hash_file(path) == qrow["sha256"]
        incumbent = selected(values["base"], values["pca"], values["hm"], tail)
        accumulator.prepare(truth, ident.endswith("_regular.png"))
        native = postprocess_map(incumbent, input_size=size, native_size=size, sigma=0.)
        accumulator.add("incumbent_f16", native.astype(np.float16).astype(np.float32))
        with np.load(path, allow_pickle=False) as archive:
            assert set(archive.files) == set(cfg["arms"])
            for arm in cfg["arms"]:
                q = archive[arm]
                assert q.dtype == np.float32 and q.shape == values["base"].shape and np.isfinite(q).all()
                fields = {"component": q, "replace": selected(values["base"], q, values["hm"], tail),
                          "add": incumbent+np.float32(.1)*np.clip(q-1, 0, 3)}
                for kind, value in fields.items():
                    native = postprocess_map(value, input_size=size, native_size=size, sigma=0.)
                    accumulator.add(arm+"_"+kind+"_f32", native)
                    accumulator.add(arm+"_"+kind+"_f16", native.astype(np.float16).astype(np.float32))
        if i % 40 == 0:
            print(f"{cat}/R75-candidates: {i+1}/{len(rows)}", flush=True)
    metrics = accumulator.finish()
    proof = read(STUDIES / "round61-support-gates/candidates.json")["categories"][cat]["aupro_005"]["ungated_f16"]
    replay = max(abs(metrics["incumbent_f16"][s]-proof[s]) for s in proof)
    result = {"identity": identity, "category": cat, "images": len(rows), "aupro_005": metrics,
              "incumbent_replay_max_absolute_error": replay, "passed": replay <= cfg["incumbent_replay_metric_tolerance"]}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((json.dumps(result, indent=2)+"\n").encode())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extracted", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    cfg = read(ROOT / CONFIG)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:"+CONFIG]))
    launch, result = read(STUDY / "launch.json"), read(STUDY / "result.json")
    assert hash_file(__file__) == launch["payload"]["sources"]["research_directed_public.py"]
    assert read(STUDY / "local-pack-readback.json")["passed"] and result["passed"]
    assert read(STUDY / "closeout.json")["visible_active_mvi_tasks"] == 0
    linear_path = STUDIES / "round71-public-completion/local-candidates.json"
    linear = read(linear_path)
    assert linear["passed"] and hash_file(linear_path) == launch["payload"]["linear_control_sha256"]
    assert linear["pinned"]["metric"] == hash_file(ROOT / "scripts/research_paired_aupro.py")
    packs = {f: hash_file(ROOT / f"artifacts/modal/output-packs/round44-{f}-public-pack/extracted/index.json") for f in ("base", "pca", "hm")}
    tails = {c: hash_file(STUDIES / "round23-head-pack/staging" / c / "index.json") for c in cfg["categories"]}
    assert packs == linear["pinned"]["packs"] and tails == linear["pinned"]["tails"]
    index_path = args.extracted / "index.json"
    assert hash_file(index_path) == result["archive"]["index_sha256"] and read(index_path)["payload_identity"] == launch["payload"]["identity"]
    pinned = {"config": hash_file(ROOT / CONFIG), "evaluator": hash_file(__file__), "metric": hash_file(ROOT / "scripts/research_paired_aupro.py"),
              "native_storage_adapter": hash_file(ROOT / "scripts/research_native_float32.py"), "query_index": hash_file(index_path),
              "linear_control": hash_file(linear_path), "packs": packs, "tails": tails,
              "incumbent": hash_file(STUDIES / "round61-support-gates/candidates.json")}
    identity = hash_object(pinned)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = {r["category"]: r for r in pool.map(evaluate, [(c, cfg, identity, str(args.extracted)) for c in cfg["categories"]])}
    passed = all(r["passed"] for r in rows.values())

    def gate(control, candidate, rule, *, from_linear=False):
        pairs = {c: {"control": (linear["categories"][c] if from_linear else r)["aupro_005"][control],
                     "candidate": r["aupro_005"][candidate]} for c, r in rows.items()}
        return decision({"replay_passed": passed, "categories": pairs}, {"categories": cfg["categories"], "decision": cfg[rule]})

    choices = {}
    for arm in cfg["arms"]:
        common = {"component": gate("global_raw_component_f16", arm+"_component_f16", "component_decision", from_linear=True),
                  "nonlinear": gate(arm+"_component_f16", arm+"_component_f16", "nonlinear_decision", from_linear=True)}
        if arm == "directed":
            common["direction"] = gate("self_component_f16", "directed_component_f16", "direction_decision")
        quant = max(abs(r["aupro_005"][arm+"_"+kind+"_f32"][s]-r["aupro_005"][arm+"_"+kind+"_f16"][s]) for r in rows.values() for kind in ("component", *cfg["utility_modes"]) for s in ("all", "regular", "shift"))
        for mode in cfg["utility_modes"]:
            name = arm+"_"+mode
            gates = {**common, "utility": gate("incumbent_f16", name+"_f16", "primary_decision")}
            if mode == "add":
                gates["preserved_pca"] = gate(arm+"_replace_f16", name+"_f16", "preserved_pca_decision")
            choices[name] = {"gates": gates, "quantization_error": quant, "macro_utility_f16": float(np.mean([r["aupro_005"][name+"_f16"]["all"] for r in rows.values()])),
                             "eligible_pilot": passed and quant <= cfg["quantization_metric_tolerance"] and all(v["passes_fusion_pilot"] for v in gates.values())}
    eligible = [n for n, r in choices.items() if r["eligible_pilot"]]
    winner = max(eligible, key=lambda n: (choices[n]["macro_utility_f16"], -cfg["tie_preference"].index(n))) if eligible else None
    output = {"passed": passed, "identity": identity, "pinned": pinned, "categories": rows, "choices": choices, "pilot_winner": winner,
              "private_eligible": False, "full_eight_required": bool(winner), "private_quality_evaluated": False, "production_promotion": False,
              "every_native_storage_conversion_asserted_exact": True, "mask_policy": "Original qualified strong masks"}
    (STUDY / "local-candidates.json").write_bytes((json.dumps(output, indent=2)+"\n").encode())
    print(json.dumps({k: v for k, v in output.items() if k not in ("pinned", "categories", "choices")}))


if __name__ == "__main__":
    main()
