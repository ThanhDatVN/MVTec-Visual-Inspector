"""R30: standalone7B NN, shared original references and normal-response correction."""

from __future__ import annotations

import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round7_common import attempt, make_payload, pca_fit, reserve_slots

STUDY = "round7-nn"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
VIEWS = ("gain080", "gain120", "gradient", "shadow")
app = modal.App("mvi-round7-nn", image=baseline.image)


def preflight_compute(payload, directory):
    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    from modal_pilot import cache

    cache.reload()
    weight = Path(payload["prepared"]["checkpoint"])
    if (
        weight.stat().st_size != payload["prepared"]["bytes"]
        or weight.resolve().name != payload["prepared"]["resolved_blob_name"]
    ):
        raise ValueError("cached checkpoint path/size differs")
    rows = {}
    for cat in payload["contract"]["categories"]:
        folder = Path("/results" + payload["pca_directory"]) / cat
        info = payload["pca_reference"]["categories"][cat]
        for name, receipt in info["files"].items():
            if hash_file(folder / name) != receipt["sha256"]:
                raise ValueError("uploaded PCA reference SHA differs")
        required = (
            payload["normal_ids"][cat] + payload["normal_order"][cat] + payload["public_order"][cat]
        )
        root = Path(payload["data_root"]) / cat / "data"
        if not all((root / identity).is_file() for identity in required):
            raise ValueError("account3 native dataset incomplete")
        if set(payload["normal_ids"][cat]) & set(payload["normal_order"][cat]):
            raise ValueError("bank/calibration image overlap")
        rows[cat] = {
            "required_RGB_paths_present": len(required),
            "reference_files_sha_passed": len(info["files"]),
            "bank_originals": 64,
            "normal_originals": len(payload["normal_order"][cat]),
            "public_original_captures": len(payload["public_order"][cat]),
        }
    result = {
        "status": "completed",
        "passed": True,
        "categories": rows,
        "scope": "Reference files streamed for SHA; dataset paths checked without opening public RGB; checkpoint uses previously verified SHA plus cached path/size",
    }
    baseline.write_json(Path(directory) / "preflight.json", result)
    baseline.results.commit()
    return {"passed": True}


def pca_maps(raw, fitted, grid, native, padded):
    from modal_local_subspaces import residual_grid, to_quarter

    residual = residual_grid(raw, fitted, grid).cpu().numpy()
    return [to_quarter(residual[li, 0], padded, native) for li in range(2)]


def smoke_compute(payload, directory):
    import time

    import numpy as np
    import torch
    from modal_dinov3_7b_maps import setup
    from modal_fixed_reference_nn import score_tokens, unit_features
    from modal_local_subspaces import replay_error
    from modal_round4_features import backend_identity, prefix_features

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    model = setup(payload)
    backend = backend_identity()
    q = [torch.tensor([[1.0, 0.0]], device="cuda"), torch.tensor([[0.2, 0.96**0.5]], device="cuda")]
    banks = [torch.eye(2, device="cuda"), torch.eye(2, device="cuda")]
    toy, _ = score_tokens(
        q, banks, torch.tensor([[1.0], [0.0]], dtype=torch.float64, device="cuda")
    )
    if int(toy["references"][0]) != 0 or abs(float(toy["directional"][0]) - 0.96**0.5 / 2) > 1e-6:
        raise ValueError("shared-reference CUDA fixture failed")
    rows = {}
    torch.cuda.reset_peak_memory_stats()
    for cat in payload["contract"]["categories"]:
        fitted, info = pca_fit(cat, payload, backend)
        errors, total_seconds = [], []
        for probe in info["probes"]:
            entry = next(r for r in payload["manifests"][cat]["entries"] if r["id"] == probe["id"])
            path = Path(payload["data_root"]) / cat / "data" / probe["id"]
            if entry["label"] or hash_file(path) != entry["sha256"]:
                raise ValueError("normal smoke RGB changed")
            torch.cuda.synchronize()
            start = time.perf_counter()
            raw, _, grid, native, padded, _ = prefix_features(model, load_image(path))
            anchor = pca_maps(raw, fitted, grid, native, padded)
            unit = unit_features(raw)
            sample_bank = [a[:16384].contiguous() for a in unit]
            response = torch.zeros((4096, 64), dtype=torch.float64, device="cuda")
            response[:64] = torch.eye(64, dtype=torch.float64, device="cuda")
            _scores, _ = score_tokens(unit, sample_bank, response)
            torch.cuda.synchronize()
            total_seconds.append(time.perf_counter() - start)
            source = Path("/results" + payload["pca_directory"]) / cat / probe["file"]
            with np.load(source, allow_pickle=False) as z:
                errors.extend(replay_error(anchor[li], z[f"raw{li}"]) for li in range(2))
            del raw, unit, sample_bank, response, _scores
        rows[cat] = {
            "raw_layer_probe_replay_rms": errors,
            "full_frame_forward_PCA_NN_seconds": total_seconds,
            "passed": max(total_seconds) <= 3.2,
        }
    peak = torch.cuda.max_memory_allocated() / 2**30
    result = {
        "status": "completed",
        "backend": backend,
        "categories": rows,
        "peak_vram_gib": peak,
        "passed": all(r["passed"] for r in rows.values()) and peak <= 73,
        "test_images_opened": 0,
        "scope": "Normal replay, original-reference fixture and full16384-point head profile; self-image probe bank is not an accuracy model",
    }
    baseline.write_json(Path(directory) / "smoke.json", result)
    baseline.results.commit()
    return {"passed": result["passed"]}


def diagnostics(model, samples, root, entries, response):
    import numpy as np
    import torch
    from modal_directional_residual import corrected_energy, photometric
    from modal_fixed_reference_nn import unit_features
    from modal_round4_features import prefix_features

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    rows = []
    for i in np.linspace(0, len(samples) - 1, 4, dtype=int):
        sample = samples[int(i)]
        identity = sample.rel_id(root)
        if sample.label or hash_file(sample.image_path) != entries[identity]["sha256"]:
            raise ValueError("diagnostic RGB identity changed")
        image = load_image(sample.image_path)
        raw, _, grid, native, _, _ = prefix_features(model, image)
        original = unit_features(raw)[1]
        generator = torch.Generator(device="cpu").manual_seed(1000 + int(i))
        positions = torch.randperm(len(original), generator=generator)[:256].to("cuda")
        ratios = {}
        for view in VIEWS:
            altered, _, _, _, _, _ = prefix_features(model, photometric(image, view))
            change = unit_features(altered)[1][positions].double() - original[positions].double()
            before = float(change.square().sum())
            if before <= 1e-15:
                raise ValueError("uninformative photometric probe")
            ratios[view] = float(corrected_energy(change, response).sum()) / before
            del altered
        yy = (torch.arange(grid[1], device="cuda") + 0.5) * 16
        xx = (torch.arange(grid[0], device="cuda") + 0.5) * 16
        inside = (
            (yy[:, None] >= 0.4 * native[1])
            & (yy[:, None] < 0.6 * native[1])
            & (xx[None] >= 0.4 * native[0])
            & (xx[None] < 0.6 * native[0])
        ).flatten()
        altered, _, _, _, _, _ = prefix_features(model, photometric(image, "local"))
        change = unit_features(altered)[1][inside].double() - original[inside].double()
        before = float(change.square().sum())
        if before <= 1e-15:
            raise ValueError("uninformative local probe")
        rows.append(
            {
                "id": identity,
                "illumination_retained_energy": ratios,
                "local_inside_retained_energy": float(corrected_energy(change, response).sum())
                / before,
            }
        )
        del raw, original, altered
    illumination = sum(v for r in rows for v in r["illumination_retained_energy"].values()) / 16
    local = sum(r["local_inside_retained_energy"] for r in rows) / 4
    return {
        "records": rows,
        "mean_illumination_retained_energy": illumination,
        "mean_local_inside_retained_energy": local,
        "passed": illumination <= 0.8 and local >= 0.8,
        "scope": "Unit-feature change at a fixed reference; reference cancels from pair differences. Local proxy area4%, no tiny-defect or FPR guarantee",
    }


def nn_map(values, grid, padded, native):
    import cv2
    import numpy as np
    from ad2_e21_fusion import quarter

    from inspector.models.base import postprocess_map

    full = postprocess_map(
        values.reshape(grid[1], grid[0]), input_size=padded, native_size=padded, sigma=0.0
    )
    full = full[: native[1], : native[0]]
    result = quarter(cv2.GaussianBlur(full.astype(np.float32), (0, 0), 4.0))
    if not np.isfinite(result).all() or np.ptp(result) <= 0:
        raise ValueError("constant/nonfinite NN map")
    return result


def calibration(maps, records):
    import numpy as np
    from ad2_e21_fusion import p95

    from inspector.evaluate import SplitPredictions

    sizes = [tuple(r["native"]) for r in records]
    meta = SplitPredictions(
        "validation",
        [r["id"] for r in records],
        np.zeros(len(records), int),
        ["good"] * len(records),
        np.zeros(len(records)),
        maps,
        sizes,
        sizes,
        [None] * len(records),
    )
    return p95(meta, 0.0)


def compute(cat, split, payload, directory):
    import hashlib

    import cv2
    import numpy as np
    import torch
    from modal_dinov3_7b_maps import setup
    from modal_directional_residual import photometric
    from modal_fixed_reference_nn import score_tokens, unit_features
    from modal_round4_features import backend_identity, prefix_features
    from modal_streaming_moments import merge_moments

    from inspector.data import discover_split
    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    baseline.data.reload()
    model = setup(payload)
    backend = backend_identity()
    smoke = json.loads((Path(directory) / "smoke.json").read_text())
    if not smoke["passed"] or smoke["backend"] != backend:
        raise ValueError("smoke/backend mismatch")
    fitted, anchor = pca_fit(cat, payload, backend)
    folder = Path(directory) / cat
    root = Path(payload["data_root"]) / cat / "data"
    entries = {r["id"]: r for r in payload["manifests"][cat]["entries"]}
    fit_key = fingerprint(
        {"payload": payload["identity"], "cat": cat, "backend": backend["identity"]}
    )
    fit_path = folder / "model.npz"
    samples = {s.rel_id(root): s for s in discover_split(root, cat, split, layout="mvtec_ad2")}
    order = payload["normal_order" if split == "validation" else "public_order"][cat]
    if set(samples) != set(order):
        raise ValueError("query IDs differ from the PCA anchor")
    samples = [samples[n] for n in order]
    torch.cuda.reset_peak_memory_stats()
    if split == "validation":
        if any(s.label for s in samples):
            raise ValueError("calibration must be normal")
        points, positions_list, moment = [[], []], [], None
        for i, identity in enumerate(payload["normal_ids"][cat]):
            path = root / identity
            if (
                entries[identity]["label"]
                or entries[identity]["split"] != "train"
                or hash_file(path) != entries[identity]["sha256"]
            ):
                raise ValueError("bank normal RGB changed")
            image = load_image(path)
            raw, _, _, _, _, _ = prefix_features(model, image)
            generator = torch.Generator(device="cpu").manual_seed(i)
            positions = torch.randperm(len(raw[0]), generator=generator)[:256].to("cuda")
            units = unit_features(raw)
            for li in range(2):
                points[li].append(units[li][positions].cpu().numpy())
            positions_list.append(positions.cpu().numpy())
            if i % 4 == 0:
                original = units[1][positions].double()
                for view in VIEWS:
                    altered, _, _, _, _, _ = prefix_features(model, photometric(image, view))
                    change = unit_features(altered)[1][positions].double() - original
                    moment = merge_moments(moment, change)
                    del altered
            if i % 16 == 0:
                print(f"{cat}: bank and unit-response fit {i + 1}/64", flush=True)
        arrays = {f"bank{li}": np.concatenate(points[li]).astype(np.float32) for li in range(2)}
        arrays["positions"] = np.stack(positions_list)
        count, _, m2 = moment
        values, vectors = torch.linalg.eigh(m2 / (count - 1))
        values = values.flip(0)
        response = vectors.flip(1)[:, :64].contiguous()
        orth = float(
            (response.T @ response - torch.eye(64, dtype=torch.float64, device="cuda")).abs().max()
        )
        if not bool(torch.isfinite(values).all()) or float(values[63]) <= 1e-12 or orth > 1e-8:
            raise ValueError("unit-response covariance numerical gate failed")
        arrays["response"] = response.cpu().numpy()
        banks = [torch.as_tensor(arrays[f"bank{li}"], device="cuda") for li in range(2)]
        if any(tuple(b.shape) != (16384, 4096) or not bool(torch.isfinite(b).all()) for b in banks):
            raise ValueError("unexpected bank size/finite state")
        norm_error = max(float((b.square().sum(1) - 1).abs().max()) for b in banks)
        if norm_error > 1e-5:
            raise ValueError("bank is not unit normalized")
        save_npz(fit_path, arrays, fit_key)
        baseline.write_json(
            folder / "fit-receipt.json",
            {
                "status": "completed",
                "key": fit_key,
                "sha256": hash_file(fit_path),
                "backend": backend,
                "bank_originals": 64,
                "bank_points": 16384,
                "points_per_original": 256,
                "bank_norm_error": norm_error,
                "response_rank": 64,
                "response_originals": 16,
                "response_vectors": count,
                "response_covariance_energy": float(values[:64].sum() / values.sum()),
                "response_orthogonality_error": orth,
                "normal_ids": payload["normal_ids"][cat],
                "bank_holdout_images_disjoint": True,
                "test_images_opened": 0,
            },
        )
        baseline.results.commit()
        del arrays, points, positions_list, moment, m2, values, vectors, raw, units, image
        torch.cuda.empty_cache()
        diag = diagnostics(model, samples, root, entries, response)
    else:
        if not all(
            json.loads((Path(directory) / c / "normal.json").read_text())["passed"]
            for c in payload["contract"]["categories"]
        ):
            raise ValueError("all normal gates required before public")
        normal = json.loads((folder / "normal.json").read_text())
        fit = json.loads((folder / "fit-receipt.json").read_text())
        if (
            fit["backend"] != backend
            or hash_file(fit_path) != fit["sha256"]
            or not verified(fit_path, fit_key)
        ):
            raise ValueError("bank/response weights changed")
        with np.load(fit_path, allow_pickle=False) as z:
            banks = [torch.as_tensor(z[f"bank{li}"].copy(), device="cuda") for li in range(2)]
            response = torch.as_tensor(z["response"].copy(), device="cuda")
    records, normal_maps, pca_layers, energy_means = [], [], [[], []], []
    for i, sample in enumerate(samples):
        identity = sample.rel_id(root)
        if (
            hash_file(sample.image_path) != entries[identity]["sha256"]
            or entries[identity]["split"] != split
        ):
            raise ValueError("query RGB changed")
        raw, _, grid, native, padded, _ = prefix_features(model, load_image(sample.image_path))
        pc = pca_maps(raw, fitted, grid, native, padded)
        scores, energy = score_tokens(unit_features(raw), banks, response)
        maps = {
            name: nn_map(scores[name].cpu().numpy(), grid, padded, native)
            for name in ("raw", "directional", "deep")
        }
        pca_score = (
            (pc[0] / anchor["p95"]["layers"][0] + pc[1] / anchor["p95"]["layers"][1])
            / 2
            / anchor["p95"]["aggregate"]
        ).astype(np.float32)
        references = scores["references"].cpu().numpy().astype(np.int32).reshape(grid[1], grid[0])
        if split == "validation":
            normal_maps.append(maps["raw"])
            for li in range(2):
                pca_layers[li].append(pc[li])
            energy_means.append(energy)
            arrays = {**maps, "pca": pca_score, "references": references}
        else:
            scalar = maps["raw"] - 0.5 * (1 - normal["alpha_squared"] ** 0.5) * maps["deep"]
            arrays = {a: maps[a] / normal["nn_p95"] for a in ("raw", "directional")}
            arrays.update(scalar=scalar / normal["nn_p95"], pca=pca_score, references=references)
        path = folder / split / (fingerprint(identity)[:24] + ".npz")
        key = fingerprint({"fit": fit_key, "id": identity, "split": split})
        save_npz(path, arrays, key)
        records.append(
            {
                "id": identity,
                "native": list(native),
                "label": int(sample.label),
                "mask": str(sample.mask_path) if sample.mask_path else None,
                "path": path.relative_to(Path(directory)).as_posix(),
                "key": key,
                "sha256": hash_file(path),
                "reference_indices_sha256": hashlib.sha256(references.tobytes()).hexdigest(),
            }
        )
        if i % 16 == 15:
            baseline.results.commit()
        if i % 32 == 0:
            print(f"{cat}/{split}: shared NN residual {i + 1}/{len(samples)}", flush=True)
        del raw, scores
    result = {
        "status": "completed",
        "records": records,
        "backend": backend,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reference_rule": "one original fused-space index shared by both layers and all NN arms",
    }
    if split == "validation":
        scales = [calibration(m, records) for m in pca_layers]
        pca_combined = [
            (a / anchor["p95"]["layers"][0] + b / anchor["p95"]["layers"][1]) / 2
            for a, b in zip(*pca_layers)
        ]
        aggregate = calibration(pca_combined, records)
        errors = [
            abs(a / b - 1)
            for a, b in zip(
                [*scales, aggregate], [*anchor["p95"]["layers"], anchor["p95"]["aggregate"]]
            )
        ]
        if max(errors) > 1e-6:
            raise ValueError("PCA normal-scale replay exceeds1e-6")
        nn_p95 = calibration(normal_maps, records)
        alpha = sum(e["directional_deep_energy"] for e in energy_means) / sum(
            e["raw_deep_energy"] for e in energy_means
        )
        result.update(
            passed=bool(
                diag["passed"]
                and 0 < alpha <= 1 + 1e-10
                and np.isfinite(nn_p95)
                and nn_p95 > 0
                and result["peak_vram_gib"] <= 73
            ),
            diagnostics=diag,
            nn_p95=nn_p95,
            alpha_squared=min(1.0, alpha),
            equal_image_weight_energy=energy_means,
            pca_normal_p95_relative_errors=errors,
            test_images_opened=0,
            scope="Normal numerical/proxy gates, not anomaly accuracy or domain-FPR guarantee",
        )
    baseline.write_json(
        folder / ("normal.json" if split == "validation" else "inference.json"), result
    )
    baseline.results.commit()
    return {"passed": result.get("passed", True)}


def evaluate(cat, payload, directory):
    import cv2
    import numpy as np
    from modal_pca_native_fusion import accumulators, add_scores, finish

    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    folder = Path(directory) / cat
    inference = json.loads((folder / "inference.json").read_text())
    rows = {r["id"]: r for r in inference["records"]}
    order = payload["public_order"][cat]
    if set(rows) != set(order):
        raise ValueError("public identity mismatch")
    records = [rows[n] for n in order]
    names = ("raw", "directional", "scalar", "pca")
    acc = {a: accumulators(records) for a in names}
    expected = {
        r["id"]: r for r in payload["manifests"][cat]["entries"] if r["split"] == "test_public"
    }
    for i, row in enumerate(records):
        path = Path(directory) / row["path"]
        if hash_file(path) != row["sha256"] or not verified(path, row["key"]):
            raise ValueError("query maps changed")
        with np.load(path, allow_pickle=False) as z:
            reference_hash = __import__("hashlib").sha256(z["references"].tobytes()).hexdigest()
            if reference_hash != row["reference_indices_sha256"]:
                raise ValueError("stored nearest references changed")
            maps = {a: z[a].copy() for a in names}
        if any(bool(np.any(maps[a] > maps["raw"] + 1e-5)) for a in ("directional", "scalar")):
            raise ValueError("corrected NN score increased")
        for name in names:
            add_scores(acc[name], maps[name], row, expected)
        if i % 40 == 0:
            print(f"{cat}: NN and PCA-anchor metrics {i + 1}/{len(records)}", flush=True)
    metrics = {a: finish(value) for a, value in acc.items()}
    anchor = payload["pca_reference"]["categories"][cat]["expected_pca_aupro_005"]
    if any(abs(metrics["pca"][s] - anchor[s]) > 1e-10 for s in ("all", "regular", "shift")):
        raise ValueError("transferred H100 PCA metric replay failed")
    result = {
        "aupro_005": metrics,
        "pca_anchor_replay_passed": True,
        "shared_reference_indices_verified": True,
        "nn_corrected_scores_nonincreasing": True,
        "public_images": len(records),
    }
    baseline.write_json(folder / "evaluation.json", result)
    baseline.results.commit()
    return result


@app.function(
    cpu=4,
    memory=16384,
    timeout=300,
    volumes=baseline.mounts,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    retries=0,
)
def preflight(payload, directory, hourly):
    return attempt(
        payload, directory, "preflight", 300, hourly, lambda: preflight_compute(payload, directory)
    )


@app.function(
    gpu="H100!",
    cpu=4,
    memory=65536,
    timeout=300,
    volumes=baseline.mounts,
    env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    retries=0,
)
def smoke(payload, directory, hourly):
    return attempt(
        payload, directory, "smoke", 300, hourly, lambda: smoke_compute(payload, directory)
    )


@app.function(
    gpu="H100!",
    cpu=4,
    memory=65536,
    timeout=600,
    volumes=baseline.mounts,
    env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
    min_containers=0,
    max_containers=2,
    scaledown_window=2,
    retries=0,
)
def normal(cat, payload, directory, hourly):
    return attempt(
        payload,
        directory,
        cat + "-normal",
        600,
        hourly,
        lambda: compute(cat, "validation", payload, directory),
    )


@app.function(
    gpu="H100!",
    cpu=4,
    memory=65536,
    timeout=600,
    volumes=baseline.mounts,
    env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
    min_containers=0,
    max_containers=2,
    scaledown_window=2,
    retries=0,
)
def public(cat, payload, directory, hourly):
    return attempt(
        payload,
        directory,
        cat + "-public",
        600,
        hourly,
        lambda: compute(cat, "test_public", payload, directory),
    )


@app.function(
    cpu=4,
    memory=16384,
    timeout=600,
    volumes=baseline.mounts,
    min_containers=0,
    max_containers=2,
    scaledown_window=2,
    retries=0,
)
def score(cat, payload, directory, hourly):
    return attempt(
        payload, directory, cat + "-score", 600, hourly, lambda: evaluate(cat, payload, directory)
    )


@app.function(
    cpu=0.125,
    memory=512,
    timeout=18000,
    volumes=baseline.mounts,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    retries=0,
)
def pipeline(payload, directory, rates):
    cfg, folder = payload["contract"], Path(directory)
    slots = [
        ("controller", 18000, rates["controller"]),
        ("preflight", 300, rates["cpu"]),
        ("smoke", 300, rates["gpu"]),
    ]
    slots += [(c + "-normal", 600, rates["gpu"]) for c in cfg["categories"]]
    slots += [(c + "-public", 600, rates["gpu"]) for c in cfg["categories"]]
    slots += [(c + "-score", 600, rates["cpu"]) for c in cfg["categories"]]
    reserve_slots(payload, directory, slots)
    status, calls = {"status": "running", "phase": "preflight"}, {}

    def persist():
        baseline.write_json(folder / "status.json", status)
        baseline.write_json(folder / "calls.json", calls)
        baseline.results.commit()

    def one(fn, stage, rate):
        job = fn.spawn(payload, directory, rate)
        calls[stage] = job.object_id
        status["phase"] = stage
        persist()
        row = job.get()
        baseline.results.reload()
        return row

    def batch(fn, phase, rate):
        status["phase"] = phase
        jobs = {c: fn.spawn(c, payload, directory, rate) for c in cfg["categories"]}
        calls.update({c + "-" + phase: j.object_id for c, j in jobs.items()})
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

    def stop(phase):
        baseline.write_json(
            folder / "result.json",
            {
                "status": "completed",
                "phase": phase,
                "passed": False,
                "public_evaluated": False,
                "production_promotion": False,
            },
        )
        status.update(status="completed", phase=phase, passed=False)
        persist()
        return status

    try:
        persist()
        if not one(preflight, "preflight", rates["cpu"])["passed"]:
            return stop("stopped_preflight_gate")
        if not one(smoke, "smoke", rates["gpu"])["passed"]:
            return stop("stopped_smoke_gate")
        normals = batch(normal, "normal", rates["gpu"])
        if not all(r["passed"] for r in normals.values()):
            return stop("stopped_normal_gate")
        batch(public, "public", rates["gpu"])
        rows = batch(score, "score", rates["cpu"])
        from modal_pca_native_fusion_report import decision

        pairs = {
            c: {"control": r["aupro_005"]["raw"], "candidate": r["aupro_005"]["directional"]}
            for c, r in rows.items()
        }
        primary = decision({"replay_passed": True, "categories": pairs}, cfg)
        anchor_pairs = {
            c: {"control": r["aupro_005"]["pca"], "candidate": r["aupro_005"]["directional"]}
            for c, r in rows.items()
        }
        anchor_cfg = {
            **cfg,
            "decision": {
                "macro_aupro_delta_min": 0,
                "worst_category_aupro_delta_min": -0.02,
                "regular_shift_macro_delta_min": 0,
            },
        }
        anchor_gate = decision({"replay_passed": True, "categories": anchor_pairs}, anchor_cfg)
        scalar_delta = sum(
            r["aupro_005"]["directional"]["all"] - r["aupro_005"]["scalar"]["all"]
            for r in rows.values()
        ) / len(rows)
        passed = (
            primary["passes_fusion_pilot"]
            and anchor_gate["passes_fusion_pilot"]
            and scalar_delta >= 0.003
        )
        result = {
            "status": "completed",
            "public_evaluated": True,
            "categories": rows,
            "primary_gate": primary,
            "pca_anchor_gate": anchor_gate,
            "macro_directional_minus_scalar": scalar_delta,
            "directionality_gate": scalar_delta >= 0.003,
            "passed": passed,
            "fusion_evaluated": False,
            "production_promotion": False,
        }
        baseline.write_json(folder / "result.json", result)
        status.update(status="completed", phase="result", passed=passed)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    names = [
        "modal_round7_nn.py",
        "modal_round7_common.py",
        "modal_round7_reference.py",
        "modal_fixed_reference_nn.py",
        "modal_directional_residual.py",
        "modal_local_subspaces.py",
        "modal_round4_features.py",
        "modal_dinov3_7b_maps.py",
        "modal_streaming_moments.py",
        "modal_pca_native_fusion.py",
        "modal_pca_native_fusion_report.py",
        "ad2_e21_fusion.py",
    ]
    payload, rates, audit = make_payload(names)
    planned = (
        rates["gpu"] * (330 + 4 * 630) / 3600
        + rates["cpu"] * (330 + 2 * 630) / 3600
        + rates["controller"] * 18030 / 3600
    )
    if planned > 5 or (ROOT / "launch.json").exists():
        raise ValueError("cap exceeded or existing launch")
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    call = pipeline.spawn(payload, directory, rates)
    baseline.write_json(
        ROOT / "launch.json",
        {
            "remote_directory": directory.removeprefix("/results"),
            "call_id": call.object_id,
            "payload": payload,
            "rates": rates,
            "planned_usd": planned,
            "budget_guard": audit,
        },
    )
    print(json.dumps({"call_id": call.object_id, "planned_usd": planned, "cap_usd": 5}))
