"""Local, replay-gated evaluation of the finite R66 native scorer family."""
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from modal_pca_native_fusion_report import decision
from research_paired_aupro import PairedPRO
from server_selected_recipe import array, pack
from server_ungated_recipe import selected

from inspector.models.base import postprocess_map
from inspector.utils.hashing import hash_file, hash_object

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"
STUDY = STUDIES / "round66-matched-native"
CONFIG = "configs/experiments/modal/round66-matched-native-v1.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate(task):
    import cv2
    from PIL import Image

    cat, phase, cfg, identity, extracted = task
    cv2.setNumThreads(2)
    target = STUDY / ("local-" + phase) / (cat + ".json")
    if target.exists():
        old = read(target)
        assert old["identity"] == identity
        return old
    parts = {f: pack(ROOT / f"artifacts/modal/output-packs/round44-{f}-public-pack/extracted") for f in ("base", "pca", "hm")}
    lookups = {f: {r["id"]: r for r in doc[cat]} for f, (_, _, doc) in parts.items()}
    reference = read(ROOT / "artifacts/modal/round16-reference/reference.json")["categories"][cat]
    rows = reference["public"]
    assert all(list(a) == [r["id"] for r in rows] for a in lookups.values())
    entries = {r["id"]: r for r in read(STUDIES / "round3-eight/launch.json")["payload"]["manifests"][cat]["entries"]}
    tail = read(STUDIES / "round23-head-pack/staging" / cat / "index.json")["tail"]
    names = ["incumbent_f16"]
    query_rows = None
    if phase == "candidates":
        index = read(Path(extracted) / "index.json")
        query_rows = index["categories"][cat]
        assert [r["id"] for r in query_rows] == [r["id"] for r in rows]
        names += [arm + "_component_f16" for arm in cfg["arms"]]
        names += [arm + "_" + kind + "_" + dtype for arm in cfg["eligible_arms"] for kind in ("component", "utility") for dtype in ("f32", "f16")
                  if not (kind == "component" and dtype == "f16")]
    accumulator = PairedPRO(names, rows)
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
        accumulator.prepare(truth, ident.endswith("_regular.png"))
        native = postprocess_map(selected(values["base"], values["pca"], values["hm"], tail), input_size=size, native_size=size, sigma=0.)
        accumulator.add("incumbent_f16", native.astype(np.float16).astype(np.float32))
        if phase == "candidates":
            query_row = query_rows[i]
            path = Path(extracted) / query_row["path"]
            assert query_row["native"] == row["native"] and query_row["input_sha256"] == entry["sha256"] and hash_file(path) == query_row["sha256"]
            with np.load(path, allow_pickle=False) as z:
                assert set(z.files) == set(cfg["arms"])
                for arm in cfg["arms"]:
                    q = z[arm]
                    assert q.dtype == np.float32 and q.shape == values["base"].shape and np.isfinite(q).all()
                    native = postprocess_map(q, input_size=size, native_size=size, sigma=0.)
                    accumulator.add(arm + "_component_f16", native.astype(np.float16).astype(np.float32))
                    if arm in cfg["eligible_arms"]:
                        accumulator.add(arm + "_component_f32", native)
                        utility = postprocess_map(selected(values["base"], q, values["hm"], tail), input_size=size, native_size=size, sigma=0.)
                        accumulator.add(arm + "_utility_f32", utility)
                        accumulator.add(arm + "_utility_f16", utility.astype(np.float16).astype(np.float32))
        if i % 40 == 0:
            print(f"{cat}/R66-{phase}: {i + 1}/{len(rows)}", flush=True)
    metrics = accumulator.finish()
    proof = read(STUDIES / "round61-support-gates/candidates.json")["categories"][cat]["aupro_005"]["ungated_f16"]
    replay_error = max(abs(metrics["incumbent_f16"][s] - proof[s]) for s in proof)
    result = {"identity": identity, "category": cat, "phase": phase, "images": len(rows), "aupro_005": metrics,
              "incumbent_replay_max_absolute_error": replay_error, "passed": replay_error <= cfg["incumbent_replay_metric_tolerance"]}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("replay", "candidates"))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--extracted", type=Path)
    args = parser.parse_args()
    cfg = read(ROOT / CONFIG)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + CONFIG]))
    pinned = {"config": hash_file(ROOT / CONFIG), "evaluator": hash_file(__file__), "metric": hash_file(ROOT / "scripts/research_paired_aupro.py"),
              "incumbent": hash_file(STUDIES / "round61-support-gates/candidates.json"),
              "packs": {f: hash_file(ROOT / f"artifacts/modal/output-packs/round44-{f}-public-pack/extracted/index.json") for f in ("base", "pca", "hm")},
              "tails": {c: hash_file(STUDIES / "round23-head-pack/staging" / c / "index.json") for c in cfg["categories"]}}
    base_identity = hash_object(pinned)
    identity = base_identity
    if args.phase == "candidates":
        replay = read(STUDY / "local-replay.json")
        assert replay["passed"] and replay["identity"] == base_identity and args.extracted
        index = read(args.extracted / "index.json")
        launch, result = read(STUDY / "launch.json"), read(STUDY / "result.json")
        assert result["passed"] and index["payload_identity"] == launch["payload"]["identity"] and index["images"] == 264
        assert hash_file(args.extracted / "index.json") == result["archive"]["index_sha256"]
        identity = hash_object({"base": base_identity, "archive": result["archive"], "payload": index["payload_identity"]})
    tasks = [(c, args.phase, cfg, identity, str(args.extracted) if args.extracted else None) for c in cfg["categories"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        evaluated = list(pool.map(evaluate, tasks))
    rows = {r["category"]: r for r in evaluated}
    output = {"passed": all(r["passed"] for r in evaluated), "identity": identity, "base_identity": base_identity,
              "pinned": pinned, "categories": rows, "private_quality_evaluated": False, "production_promotion": False}
    if args.phase == "candidates":
        legacy = read(STUDY / "launch.json")["payload"]["legacy"]["pca_reference"]["categories"]
        legacy_errors = {c: max(abs(rows[c]["aupro_005"]["global_raw_component_f16"][s] - legacy[c]["expected_pca_aupro_005"][s]) for s in ("all", "regular", "shift")) for c in rows}
        output["legacy_h100_raw_errors"] = legacy_errors
        output["passed"] = output["passed"] and max(legacy_errors.values()) <= cfg["legacy_h100_raw_metric_tolerance"]
        choices = {}
        for arm in cfg["eligible_arms"]:
            contrasts = [("component", "global_raw_component_f16", arm + "_component_f16", cfg["component_decision"]),
                         ("utility", "incumbent_f16", arm + "_utility_f16", cfg["primary_decision"])]
            contrasts += [("matched_" + control, control + "_component_f16", arm + "_component_f16", cfg["matched_decision"])
                          for control in cfg["additional_component_contrasts"].get(arm, [])]
            gates = {n: decision({"replay_passed": output["passed"], "categories": {c: {"control": r["aupro_005"][control], "candidate": r["aupro_005"][candidate]} for c, r in rows.items()}},
                                  {"categories": cfg["categories"], "decision": rule}) for n, control, candidate, rule in contrasts}
            quant = max(abs(r["aupro_005"][arm + "_" + kind + "_f32"][s] - r["aupro_005"][arm + "_" + kind + "_f16"][s])
                        for r in rows.values() for kind in ("component", "utility") for s in ("all", "regular", "shift"))
            choices[arm] = {"gates": gates, "quantization_error": quant,
                            "macro_utility_f16": float(np.mean([r["aupro_005"][arm + "_utility_f16"]["all"] for r in rows.values()])),
                            "eligible_pilot": output["passed"] and quant <= cfg["quantization_metric_tolerance"] and all(g["passes_fusion_pilot"] for g in gates.values())}
        eligible = [n for n, r in choices.items() if r["eligible_pilot"]]
        winner = max(eligible, key=lambda n: (choices[n]["macro_utility_f16"], -cfg["tie_preference"].index(n))) if eligible else None
        output.update(choices=choices, pilot_winner=winner, private_eligible=False, full_eight_required=bool(winner))
    STUDY.mkdir(parents=True, exist_ok=True)
    (STUDY / ("local-" + args.phase + ".json")).write_bytes((json.dumps(output, indent=2) + "\n").encode())
    print(json.dumps({k: v for k, v in output.items() if k not in ("pinned", "categories", "choices")}))


if __name__ == "__main__":
    main()
