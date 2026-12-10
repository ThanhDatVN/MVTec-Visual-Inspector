"""Conditional R31: evaluate only the frozen raw NN bank against the H100 PCA anchor."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round7_common import attempt, pca_fit, reserve_slots
from modal_round7_nn import nn_map, pca_maps, preflight_compute
from modal_round7_warm import make_payload as warm_payload

STUDY = "round7-nn-baseline"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-round7-nn-baseline", image=baseline.image)


def make_payload(names):
    payload, rates, audit = warm_payload(names)
    parent = baseline.REPO / "reports/studies/modal/round7-nn-warm"
    final = json.loads((parent / "final-billing-and-apps.json").read_text())
    assert final["root_call"]["status"] == "completed"
    assert final["root_call"]["phase"] == "stopped_normal_gate"
    assert all(final["source_checks"].values())
    assert final["apps"] and all(int(a["tasks"]) == 0 for a in final["apps"])
    launch = json.loads((parent / "launch.json").read_text())
    cfg = json.loads((baseline.REPO / "configs/experiments/modal/round7-nn-baseline-v1.json").read_text())
    assert cfg["budget_usd"] == 2.4 and cfg["categories"] == payload["contract"]["categories"]
    files, proxy_passes = {}, []
    for cat in cfg["categories"]:
        folder = parent / cat
        normal = json.loads((folder / "normal.json").read_text())
        fit = json.loads((folder / "fit-receipt.json").read_text())
        assert normal["status"] == "completed" and normal["test_images_opened"] == 0
        assert 0 < normal["nn_p95"] < float("inf") and normal["peak_vram_gib"] <= 73
        assert max(normal["pca_normal_p95_relative_errors"]) <= 1e-6
        assert fit["bank_points"] == 16384 and fit["bank_norm_error"] <= 1e-5
        assert fit["normal_ids"] == payload["normal_ids"][cat]
        assert len(normal["records"]) == len(payload["normal_order"][cat])
        proxy_passes.append(normal["diagnostics"]["passed"])
        files[cat] = {
            n: hashlib.sha256((folder / n).read_bytes()).hexdigest()
            for n in ("normal.json", "fit-receipt.json", "model.json")
        }
    assert not all(proxy_passes)
    assert audit["gross_before_usd"] + cfg["budget_usd"] + 2 <= 25
    payload.update(contract=cfg, parent={
        "directory": launch["remote_directory"], "identity": launch["payload"]["identity"],
        "metadata_sha256": files,
        "result_sha256": hashlib.sha256((parent / "result.json").read_bytes()).hexdigest(),
    })
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    audit.update(new_cap_usd=2.4, activation="Audited R30b projection proxy FAIL; frozen raw architecture only")
    return payload, rates, audit


def parent_state(cat, payload, backend):
    import numpy as np
    import torch

    from inspector.utils.hashing import hash_file

    parent = Path("/results" + payload["parent"]["directory"])
    if hash_file(parent / "result.json") != payload["parent"]["result_sha256"]:
        raise ValueError("parent result changed")
    folder = parent / cat
    for name, digest in payload["parent"]["metadata_sha256"][cat].items():
        if hash_file(folder / name) != digest:
            raise ValueError("parent metadata changed")
    normal = json.loads((folder / "normal.json").read_text())
    fit = json.loads((folder / "fit-receipt.json").read_text())
    if normal["backend"] != backend or fit["backend"] != backend:
        raise ValueError("parent backend changed")
    path = folder / "model.npz"
    if hash_file(path) != fit["sha256"] or not verified(path, fit["key"]):
        raise ValueError("parent bank changed")
    # NPZ members are loaded lazily: response is never read or passed to a scorer.
    with np.load(path, allow_pickle=False) as z:
        banks = [torch.as_tensor(z[f"bank{i}"].copy(), device="cuda") for i in range(2)]
    if any(tuple(b.shape) != (16384, 4096) or not bool(torch.isfinite(b).all()) for b in banks):
        raise ValueError("invalid frozen bank")
    return parent, normal, banks


def compute(cat, payload, directory, replay):
    import cv2
    import numpy as np
    import torch
    from modal_dinov3_7b_maps import setup
    from modal_fixed_reference_nn import unit_features
    from modal_local_subspaces import replay_error
    from modal_raw_reference_nn import score_raw_tokens
    from modal_round4_features import backend_identity, prefix_features

    from inspector.data import discover_split
    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    baseline.data.reload()
    model = setup(payload)
    backend = backend_identity()
    parent, normal, banks = parent_state(cat, payload, backend)
    fitted, anchor = pca_fit(cat, payload, backend)
    folder = Path(directory) / cat
    root = Path(payload["data_root"]) / cat / "data"
    split = "validation" if replay else "test_public"
    entries = {r["id"]: r for r in payload["manifests"][cat]["entries"]}
    samples = {s.rel_id(root): s for s in discover_split(root, cat, split, layout="mvtec_ad2")}
    if replay:
        order = payload["normal_order"][cat][:2]
        old = {r["id"]: r for r in normal["records"]}
        q = [torch.tensor([[1.0, 0.0]], device="cuda"), torch.tensor([[0.2, 0.96**0.5]], device="cuda")]
        fixture, refs = score_raw_tokens(q, [torch.eye(2, device="cuda")] * 2)
        expected = (0.8**2 + 0.96) ** 0.5 / 2
        if int(refs[0]) != 0 or abs(float(fixture[0]) - expected) > 1e-6:
            raise ValueError("raw shared-reference CUDA fixture failed")
    else:
        for c in payload["contract"]["categories"]:
            gate = json.loads((Path(directory) / c / "replay.json").read_text())
            if not gate["passed"]:
                raise ValueError("all raw normal replays required before public")
        order = payload["public_order"][cat]
        if set(samples) != set(order):
            raise ValueError("public identity mismatch")
    torch.cuda.reset_peak_memory_stats()
    records, errors = [], []
    for i, identity in enumerate(order):
        sample = samples[identity]
        if hash_file(sample.image_path) != entries[identity]["sha256"] or entries[identity]["split"] != split:
            raise ValueError("RGB identity changed")
        raw, _, grid, native, padded, _ = prefix_features(model, load_image(sample.image_path))
        values, nearest = score_raw_tokens(unit_features(raw), banks)
        score = nn_map(values.cpu().numpy(), grid, padded, native)
        references = nearest.cpu().numpy().astype(np.int32).reshape(grid[1], grid[0])
        if replay:
            row = old[identity]
            path = parent / row["path"]
            if sample.label or hash_file(path) != row["sha256"] or not verified(path, row["key"]):
                raise ValueError("normal replay reference changed")
            with np.load(path, allow_pickle=False) as z:
                error = replay_error(score, z["raw"])
                same_indices = np.array_equal(references, z["references"])
            if error > 1e-5 or not same_indices:
                raise ValueError("raw-only scorer differs from frozen normal maps/references")
            errors.append({"id": identity, "relative_rms": error, "same_indices": same_indices})
        else:
            pc = pca_maps(raw, fitted, grid, native, padded)
            pca = ((pc[0] / anchor["p95"]["layers"][0] + pc[1] / anchor["p95"]["layers"][1])
                   / 2 / anchor["p95"]["aggregate"]).astype(np.float32)
            path = folder / split / (fingerprint(identity)[:24] + ".npz")
            key = fingerprint({"payload": payload["identity"], "id": identity})
            save_npz(path, {"raw": score / normal["nn_p95"], "pca": pca, "references": references}, key)
            records.append({
                "id": identity, "native": list(native), "label": int(sample.label),
                "mask": str(sample.mask_path) if sample.mask_path else None,
                "path": path.relative_to(Path(directory)).as_posix(), "key": key, "sha256": hash_file(path),
                "reference_indices_sha256": hashlib.sha256(references.tobytes()).hexdigest(),
            })
        if i % 16 == 15:
            baseline.results.commit()
        if i % 32 == 0:
            print(f"{cat}/{split}: raw-only NN {i + 1}/{len(order)}", flush=True)
        del raw, values, nearest
    peak = torch.cuda.max_memory_allocated() / 2**30
    if peak > 73:
        raise ValueError("raw NN memory cap exceeded")
    result = {"status": "completed", "passed": True, "backend": backend, "peak_vram_gib": peak,
              "projection_loaded": False, "nn_p95": normal["nn_p95"]}
    if replay:
        result.update(probes=errors, test_images_opened=0)
    else:
        result.update(records=records)
    baseline.write_json(folder / ("replay.json" if replay else "inference.json"), result)
    baseline.results.commit()
    return {"passed": True}


def evaluate(cat, payload, directory):
    import cv2
    import numpy as np
    from modal_pca_native_fusion import accumulators, add_scores, finish

    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    folder = Path(directory) / cat
    rows = json.loads((folder / "inference.json").read_text())["records"]
    assert [r["id"] for r in rows] == payload["public_order"][cat]
    acc = {a: accumulators(rows) for a in ("raw", "pca")}
    expected = {r["id"]: r for r in payload["manifests"][cat]["entries"] if r["split"] == "test_public"}
    for row in rows:
        path = Path(directory) / row["path"]
        if hash_file(path) != row["sha256"] or not verified(path, row["key"]):
            raise ValueError("public maps changed")
        with np.load(path, allow_pickle=False) as z:
            if set(z.files) != {"raw", "pca", "references"}:
                raise ValueError("unexpected public arm")
            if hashlib.sha256(z["references"].tobytes()).hexdigest() != row["reference_indices_sha256"]:
                raise ValueError("nearest indices changed")
            for a in acc:
                add_scores(acc[a], z[a], row, expected)
    metrics = {a: finish(v) for a, v in acc.items()}
    anchor = payload["pca_reference"]["categories"][cat]["expected_pca_aupro_005"]
    if any(abs(metrics["pca"][s] - anchor[s]) > 1e-10 for s in ("all", "regular", "shift")):
        raise ValueError("PCA quality anchor replay failed")
    result = {"aupro_005": metrics, "pca_anchor_replay_passed": True,
              "reference_indices_verified": True, "public_images": len(rows), "projection_evaluated": False}
    baseline.write_json(folder / "evaluation.json", result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=300, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def preflight(payload, directory, hourly):
    return attempt(payload, directory, "preflight", 300, hourly, lambda: preflight_compute(payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=120, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0,
              max_containers=2, scaledown_window=2, retries=0)
def replay(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-replay", 120, hourly, lambda: compute(cat, payload, directory, True))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=600, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0,
              max_containers=2, scaledown_window=2, retries=0)
def public(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-public", 600, hourly, lambda: compute(cat, payload, directory, False))


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def score(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-score", 600, hourly, lambda: evaluate(cat, payload, directory))


@app.function(cpu=0.125, memory=512, timeout=18000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    cfg, folder = payload["contract"], Path(directory)
    slots = [("controller", 18000, rates["controller"]), ("preflight", 300, rates["cpu"])]
    for stage, seconds, rate in (("replay", 120, "gpu"), ("public", 600, "gpu"), ("score", 600, "cpu")):
        slots += [(c + "-" + stage, seconds, rates[rate]) for c in cfg["categories"]]
    reserve_slots(payload, directory, slots)
    status, calls = {"status": "running", "phase": "preflight"}, {}

    def persist():
        baseline.write_json(folder / "status.json", status)
        baseline.write_json(folder / "calls.json", calls)
        baseline.results.commit()

    def batch(fn, stage, rate):
        status["phase"] = stage
        jobs = {c: fn.spawn(c, payload, directory, rate) for c in cfg["categories"]}
        calls.update({c + "-" + stage: j.object_id for c, j in jobs.items()})
        persist()
        rows, errors = {}, []
        for c, job in jobs.items():
            try:
                rows[c] = job.get()
            except Exception as exc:
                errors.append(c + ": " + str(exc)[:300])
        baseline.results.reload()
        if errors:
            raise RuntimeError("; ".join(errors))
        return rows

    try:
        job = preflight.spawn(payload, directory, rates["cpu"])
        calls["preflight"] = job.object_id
        persist()
        if not job.get()["passed"]:
            raise ValueError("preflight failed")
        baseline.results.reload()
        batch(replay, "replay", rates["gpu"])
        batch(public, "public", rates["gpu"])
        rows = batch(score, "score", rates["cpu"])
        from modal_pca_native_fusion_report import decision

        pairs = {c: {"control": r["aupro_005"]["pca"], "candidate": r["aupro_005"]["raw"]} for c, r in rows.items()}
        gate = decision({"replay_passed": True, "categories": pairs}, cfg)
        passed = gate["passes_fusion_pilot"]
        result = {"status": "completed", "public_evaluated": True, "categories": rows,
                  "primary_gate": gate, "passed": passed, "projection_evaluated": False,
                  "fusion_evaluated": False, "production_promotion": False}
        baseline.write_json(folder / "result.json", result)
        status.update(status="completed", phase="result", passed=passed)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    names = [
        "modal_round7_baseline.py", "modal_raw_reference_nn.py", "modal_round7_nn.py",
        "modal_round7_common.py", "modal_round7_reference.py", "modal_fixed_reference_nn.py",
        "modal_directional_residual.py", "modal_local_subspaces.py", "modal_round4_features.py",
        "modal_dinov3_7b_maps.py", "modal_streaming_moments.py", "modal_pca_native_fusion.py",
        "modal_pca_native_fusion_report.py", "ad2_e21_fusion.py",
    ]
    payload, rates, audit = make_payload(names)
    planned = (rates["gpu"] * (2 * 150 + 2 * 630) + rates["cpu"] * (330 + 2 * 630)
               + rates["controller"] * 18030) / 3600
    if planned > 2.4 or (ROOT / "launch.json").exists():
        raise ValueError("cap exceeded or existing launch")
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    call = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {
        "remote_directory": directory.removeprefix("/results"), "call_id": call.object_id,
        "payload": payload, "rates": rates, "planned_usd": planned, "budget_guard": audit,
    })
    print(json.dumps({"call_id": call.object_id, "planned_usd": planned, "cap_usd": 2.4}))
