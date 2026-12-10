"""R29: correct a frozen deep PCA residual, with a normal energy-matched scalar control."""

from __future__ import annotations

import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round4_common import attempt, reserve_slots
from modal_round5_local import global_fit
from modal_round6_common import make_payload, mask_reference

STUDY = "round6-response"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
VIEWS = ("gain080", "gain120", "gradient", "shadow")
app = modal.App("mvi-round6-response", image=baseline.image)


def raw_features(model, path):
    from modal_round4_features import prefix_features

    from inspector.data.transforms import load_image

    return prefix_features(model, load_image(path))


def energy_maps(raw, fitted, grid, native, padded, response=None):
    import numpy as np
    import torch
    from modal_directional_residual import corrected_energy, explicit_residual
    from modal_local_subspaces import to_quarter

    maps, totals, corrected = [], [], []
    for li, tokens in enumerate(raw):
        mean, basis = fitted[li][0]
        parts, correction = [], []
        total, total_corr = 0.0, 0.0
        for start in range(0, len(tokens), 512):
            residual = explicit_residual(tokens[start : start + 512], mean, basis)
            values = residual.square().sum(1)
            total += float(values.sum())
            parts.append(values.float())
            if li == 1 and response is not None:
                value = corrected_energy(residual, response)
                if bool((value > values + 1e-8).any()):
                    raise ValueError("orthogonal correction increased energy")
                total_corr += float(value.sum())
                correction.append(value.float())
        maps.append(
            to_quarter(torch.cat(parts).reshape(grid[1], grid[0]).cpu().numpy(), padded, native)
        )
        totals.append(total / len(tokens))
        if correction:
            corrected = to_quarter(
                torch.cat(correction).reshape(grid[1], grid[0]).cpu().numpy(), padded, native
            )
            totals.append(total_corr / len(tokens))
    if not all(np.isfinite(v) and v > 0 for v in totals):
        raise ValueError("nonfinite/empty residual energy")
    return maps, corrected, totals


def smoke_compute(payload, directory):
    import numpy as np
    import torch
    from modal_dinov3_7b_maps import setup
    from modal_local_subspaces import replay_error
    from modal_round4_features import backend_identity

    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    model = setup(payload)
    backend = backend_identity()
    rows = {}
    for cat in payload["contract"]["categories"]:
        _old, normal, fitted = global_fit(cat, payload, backend)
        row = normal["records"][0]
        entry = next(e for e in payload["manifests"][cat]["entries"] if e["id"] == row["id"])
        path = Path(payload["data_root"]) / cat / "data" / row["id"]
        if entry["label"] or entry["split"] != "validation" or hash_file(path) != entry["sha256"]:
            raise ValueError("smoke identity changed")
        raw, _, grid, native, padded, _ = raw_features(model, path)
        maps, _, _ = energy_maps(raw, fitted, grid, native, padded)
        source = Path("/results" + payload["paired_directory"]) / row["path"]
        if hash_file(source) != row["sha256"] or not verified(source, row["key"]):
            raise ValueError("raw normal map changed")
        with np.load(source, allow_pickle=False) as z:
            errors = [replay_error(maps[i], z[f"raw{i}"]) for i in range(2)]
        rows[cat] = {
            "id": row["id"],
            "native": list(native),
            "grid": list(grid),
            "raw_replay_rms": errors,
        }
        del raw
    # Verify independent known projection geometry using the actual Torch execution path.
    from modal_directional_residual import corrected_energy

    r = torch.tensor([[3.0, 4.0, 2.0, 1.0]], dtype=torch.float64, device="cuda")
    u = torch.eye(4, dtype=torch.float64, device="cuda")[:, :2]
    if abs(float(corrected_energy(r, u)) - 5) > 1e-12:
        raise ValueError("projection geometry fixture failed")
    peak = torch.cuda.max_memory_allocated() / 2**30
    result = {
        "status": "completed",
        "passed": peak <= 73,
        "backend": backend,
        "categories": rows,
        "peak_vram_gib": peak,
        "test_images_opened": 0,
    }
    baseline.write_json(Path(directory) / "smoke.json", result)
    baseline.results.commit()
    return {"passed": result["passed"]}


def diagnostics(model, samples, entries, root, fitted, response):
    import numpy as np
    import torch
    from modal_directional_residual import corrected_energy, explicit_residual, photometric
    from modal_round4_features import prefix_features

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    rows = []
    for i in np.linspace(0, len(samples) - 1, 4, dtype=int):
        sample = samples[int(i)]
        identity = sample.rel_id(root)
        if sample.label or hash_file(sample.image_path) != entries[identity]["sha256"]:
            raise ValueError("normal diagnostic identity changed")
        image = load_image(sample.image_path)
        raw, _, grid, native, _, _ = prefix_features(model, image)
        generator = torch.Generator(device="cpu").manual_seed(1000 + int(i))
        positions = torch.randperm(len(raw[1]), generator=generator)[:256].to("cuda")
        mean, basis = fitted[1][0]
        original = explicit_residual(raw[1][positions], mean, basis)
        ratios = {}
        for view in VIEWS:
            altered, _, _, _, _, _ = prefix_features(model, photometric(image, view))
            change = explicit_residual(altered[1][positions], mean, basis) - original
            before = float(change.square().sum())
            if before <= 1e-12:
                raise ValueError("uninformative illumination probe")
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
        change = explicit_residual(altered[1][inside], mean, basis) - explicit_residual(
            raw[1][inside], mean, basis
        )
        before = float(change.square().sum())
        if before <= 1e-12:
            raise ValueError("uninformative local-contrast probe")
        local_ratio = float(corrected_energy(change, response).sum()) / before
        rows.append(
            {
                "id": identity,
                "illumination_retained_energy": ratios,
                "local_inside_retained_energy": local_ratio,
            }
        )
        del raw, altered
    illumination = sum(v for row in rows for v in row["illumination_retained_energy"].values()) / 16
    local = sum(row["local_inside_retained_energy"] for row in rows) / 4
    return {
        "records": rows,
        "mean_illumination_retained_energy": illumination,
        "mean_local_inside_retained_energy": local,
        "passed": illumination <= 0.8 and local >= 0.8,
        "scope": "Held normal perturbation proxy, not defect recall or domain-shift guarantee",
    }


def compute(cat, split, payload, directory):
    import cv2
    import numpy as np
    import torch
    from modal_dinov3_7b_maps import setup
    from modal_directional_residual import explicit_residual, photometric
    from modal_local_subspaces import replay_error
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
        raise ValueError("smoke/backend changed")
    old, oldnormal, fitted = global_fit(cat, payload, backend)
    folder = Path(directory) / cat
    root = Path(payload["data_root"]) / cat / "data"
    entries = {r["id"]: r for r in payload["manifests"][cat]["entries"]}
    fit_key = fingerprint(
        {"payload": payload["identity"], "cat": cat, "backend": backend["identity"]}
    )
    fit_path = folder / "response.npz"
    samples = list(discover_split(root, cat, split, layout="mvtec_ad2"))
    torch.cuda.reset_peak_memory_stats()
    if split == "validation":
        if any(s.label for s in samples):
            raise ValueError("calibration must be normal")
        moment = None
        ids = payload["normal_ids"][cat][::4]
        mean, basis = fitted[1][0]
        for i, identity in enumerate(ids):
            path = root / identity
            if (
                entries[identity]["label"]
                or entries[identity]["split"] != "train"
                or hash_file(path) != entries[identity]["sha256"]
            ):
                raise ValueError("response-fit normal changed")
            image = load_image(path)
            raw, _, _, _, _, _ = prefix_features(model, image)
            generator = torch.Generator(device="cpu").manual_seed(i)
            positions = torch.randperm(len(raw[1]), generator=generator)[:256].to("cuda")
            original = explicit_residual(raw[1][positions], mean, basis)
            for view in VIEWS:
                altered, _, _, _, _, _ = prefix_features(model, photometric(image, view))
                change = explicit_residual(altered[1][positions], mean, basis) - original
                moment = merge_moments(moment, change)
                del altered
            if i % 4 == 0:
                print(f"{cat}: illumination response fit {i + 1}/16", flush=True)
        count, _, m2 = moment
        values, vectors = torch.linalg.eigh(m2 / (count - 1))
        values = values.flip(0)
        response = vectors.flip(1)[:, :64].contiguous()
        orthogonal = float(
            (response.T @ response - torch.eye(64, device="cuda", dtype=torch.float64)).abs().max()
        )
        pca_overlap = float((basis.T @ response).abs().max())
        if (
            min(float(values[63]), float(values.sum())) <= 1e-12
            or not bool(torch.isfinite(values).all())
            or max(orthogonal, pca_overlap) > 1e-8
        ):
            raise ValueError("response PCA numerical/orthogonality gate failed")
        check = {
            "rank": 64,
            "normal_originals": len(ids),
            "response_vectors": count,
            "retained_covariance_energy": float(values[:64].sum() / values.sum()),
            "orthogonality_error": orthogonal,
            "raw_pca_overlap_max": pca_overlap,
        }
        save_npz(fit_path, {"response_basis": response.cpu().numpy()}, fit_key)
        baseline.write_json(
            folder / "fit-receipt.json",
            {
                "status": "completed",
                "backend": backend,
                "key": fit_key,
                "sha256": hash_file(fit_path),
                "checks": check,
                "normal_ids": ids,
                "test_images_opened": 0,
            },
        )
        baseline.results.commit()
        del moment, m2, values, vectors, raw, image, original, change
        torch.cuda.empty_cache()
        diag = diagnostics(model, samples, entries, root, fitted, response)
    else:
        if not all(
            json.loads((Path(directory) / c / "normal.json").read_text())["passed"]
            for c in payload["contract"]["categories"]
        ):
            raise ValueError("all normal proxy gates required before public")
        normal = json.loads((folder / "normal.json").read_text())
        fit = json.loads((folder / "fit-receipt.json").read_text())
        if (
            fit["backend"] != backend
            or hash_file(fit_path) != fit["sha256"]
            or not verified(fit_path, fit_key)
        ):
            raise ValueError("response fit changed")
        with np.load(fit_path, allow_pickle=False) as z:
            response = torch.as_tensor(z["response_basis"].copy(), device="cuda")
    source_rows = (
        oldnormal["records"]
        if split == "validation"
        else json.loads((old / "inference.json").read_text())["records"]
    )
    source_rows = {r["id"]: r for r in source_rows}
    if {s.rel_id(root) for s in samples} != set(source_rows):
        raise ValueError("candidate/control query ID mismatch")
    records, errors, means = [], [], []
    scales, aggregate = oldnormal["p95"]["raw"]["layers"], oldnormal["p95"]["raw"]["aggregate"]
    for i, sample in enumerate(samples):
        identity = sample.rel_id(root)
        if (
            hash_file(sample.image_path) != entries[identity]["sha256"]
            or entries[identity]["split"] != split
        ):
            raise ValueError("query RGB changed")
        raw, _, grid, native, padded, _ = raw_features(model, sample.image_path)
        maps, directional, energy = energy_maps(raw, fitted, grid, native, padded, response)
        row = source_rows[identity]
        source = Path("/results" + payload["paired_directory"]) / row["path"]
        if (
            hash_file(source) != row["sha256"]
            or not verified(source, row["key"])
            or row["native"] != list(native)
            or row["label"] != int(sample.label)
        ):
            raise ValueError("R25 map/geometry changed")
        with np.load(source, allow_pickle=False) as z:
            if split == "validation":
                errors += [replay_error(maps[li], z[f"raw{li}"]) for li in range(2)]
                arrays = {"raw0": maps[0], "raw1": maps[1], "directional1": directional}
                means.append({"raw_deep": energy[1], "directional_deep": energy[2]})
            else:
                raw_map = ((maps[0] / scales[0] + maps[1] / scales[1]) / 2 / aggregate).astype(
                    np.float32
                )
                errors.append(replay_error(raw_map, z["raw"]))
                arrays = {
                    "directional": (
                        (maps[0] / scales[0] + directional / scales[1]) / 2 / aggregate
                    ).astype(np.float32),
                    "scalar": (
                        (maps[0] / scales[0] + normal["alpha_squared"] * maps[1] / scales[1])
                        / 2
                        / aggregate
                    ).astype(np.float32),
                }
        path = folder / split / (fingerprint(identity)[:24] + ".npz")
        key = fingerprint({"fit": fit_key, "id": identity, "split": split})
        save_npz(path, arrays, key)
        records.append(
            {
                "id": identity,
                "native": list(native),
                "label": int(sample.label),
                "path": path.relative_to(Path(directory)).as_posix(),
                "key": key,
                "sha256": hash_file(path),
            }
        )
        if i % 16 == 15:
            baseline.results.commit()
        if i % 32 == 0:
            print(f"{cat}/{split}: directional PCA residual {i + 1}/{len(samples)}", flush=True)
        del raw
    result = {
        "status": "completed",
        "records": records,
        "backend": backend,
        "max_raw_replay_rms": max(errors),
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    if split == "validation":
        alpha = sum(m["directional_deep"] for m in means) / sum(m["raw_deep"] for m in means)
        passed = diag["passed"] and 0 < alpha <= 1 + 1e-10 and result["peak_vram_gib"] <= 73
        result.update(
            passed=bool(passed),
            diagnostics=diag,
            alpha_squared=min(1.0, alpha),
            equal_image_weight_energy=means,
            frozen_layer_p95=scales,
            frozen_aggregate_p95=aggregate,
            test_images_opened=0,
            scope="Normal proxy/numerical gates only; no IID image-FPR or anomaly-recall guarantee",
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
    from modal_round5_common import paired_folder

    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    base = Path("/results" + payload["reference_directory"])
    if hash_file(base / "result.json") != payload["reference_sha256"]:
        raise ValueError("R20 result changed")
    source = json.loads((base / cat / "evaluation.json").read_text())
    paired = paired_folder(cat, payload)
    old = json.loads((paired / "evaluation.json").read_text())
    global_rows = {
        r["id"]: r for r in json.loads((paired / "inference.json").read_text())["records"]
    }
    folder = Path(directory) / cat
    rows = {r["id"]: r for r in json.loads((folder / "inference.json").read_text())["records"]}
    records = source["records"]
    if set(rows) != set(global_rows) or set(rows) != {r["id"] for r in records}:
        raise ValueError("query identities changed")
    expected = {
        r["id"]: r for r in payload["manifests"][cat]["entries"] if r["split"] == "test_public"
    }
    acc = {a: accumulators(records) for a in ("raw", "directional", "scalar")}
    monotone = True
    for i, row in enumerate(records):
        new, gr = rows[row["id"]], global_rows[row["id"]]
        if new["native"] != row["native"] or new["label"] != row["label"]:
            raise ValueError("query geometry/label mismatch")
        paths = (
            (base / row["path"], row),
            (Path(directory) / new["path"], new),
            (Path("/results" + payload["paired_directory"]) / gr["path"], gr),
        )
        for path, receipt in paths:
            if hash_file(path) != receipt["sha256"] or not verified(path, receipt["key"]):
                raise ValueError("score-map SHA/marker changed")
        with np.load(paths[0][0], allow_pickle=False) as z:
            b = z["control"].copy()
        with np.load(paths[1][0], allow_pickle=False) as z:
            maps = {a: z[a].copy() for a in ("directional", "scalar")}
        with np.load(paths[2][0], allow_pickle=False) as z:
            maps["raw"] = z["raw"].copy()
        monotone &= all(
            bool(np.all(maps[a] <= maps["raw"] + 1e-5)) for a in ("directional", "scalar")
        )
        for arm, m in maps.items():
            fused = b + 0.1 * np.clip(m - 1, 0, 3) * (b >= 1)
            add_scores(acc[arm], fused, row, expected)
        if i % 40 == 0:
            print(f"{cat}: directional versus scalar metrics {i + 1}/{len(records)}", flush=True)
    metrics = {a: finish(value) for a, value in acc.items()}
    if not monotone or any(
        abs(metrics["raw"][s] - old["aupro_005"]["Fraw"][s]) > 1e-10
        for s in ("all", "regular", "shift")
    ):
        raise ValueError("raw metric replay or nonincreasing-score invariant failed")
    masks = mask_reference(payload)["categories"][cat]["masks"]
    if masks != payload["reference"]["categories"][cat]["masks"]["control"]:
        raise ValueError("inherited B mask metrics mismatch")
    result = {
        "aupro_005": metrics,
        "control_replay_passed": True,
        "corrected_scores_nonincreasing": True,
        "all_arms_inherit_B_masks": masks,
        "mask_scope": "Pinned R28 masks unchanged; no new mask scoring",
    }
    baseline.write_json(folder / "evaluation.json", result)
    baseline.results.commit()
    return result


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
    timeout=400,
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
        400,
        hourly,
        lambda: compute(cat, "validation", payload, directory),
    )


@app.function(
    gpu="H100!",
    cpu=4,
    memory=65536,
    timeout=500,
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
        500,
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
    slots = [("controller", 18000, rates["controller"]), ("smoke", 300, rates["gpu"])]
    slots += [(c + "-normal", 400, rates["gpu"]) for c in cfg["categories"]]
    slots += [(c + "-public", 500, rates["gpu"]) for c in cfg["categories"]]
    slots += [(c + "-score", 600, rates["cpu"]) for c in cfg["categories"]]
    reserve_slots(payload, directory, slots)
    status, calls = {"status": "running", "phase": "smoke"}, {}

    def persist():
        baseline.write_json(folder / "status.json", status)
        baseline.write_json(folder / "calls.json", calls)
        baseline.results.commit()

    def batch(fn, phase, rate):
        status["phase"] = phase
        jobs = {c: fn.spawn(c, payload, directory, rate) for c in cfg["categories"]}
        calls.update({c + "-" + phase: j.object_id for c, j in jobs.items()})
        persist()
        rows, errors = {}, []
        for cat, job in jobs.items():
            try:
                rows[cat] = job.get()
            except Exception as exc:
                errors.append(cat + ": " + str(exc)[:300])
        baseline.results.reload()
        if errors:
            raise RuntimeError("; ".join(errors))
        return rows

    try:
        persist()
        probe = smoke.remote(payload, directory, rates["gpu"])
        baseline.results.reload()
        if not probe["passed"]:
            raise ValueError("smoke failed")
        normals = batch(normal, "normal", rates["gpu"])
        if not all(r["passed"] for r in normals.values()):
            diagnostics_rows = {
                c: json.loads((folder / c / "normal.json").read_text())["diagnostics"]
                for c in cfg["categories"]
            }
            result = {
                "status": "completed",
                "phase": "stopped_normal_gate",
                "normal_diagnostics": diagnostics_rows,
                "passed": False,
                "public_evaluated": False,
                "production_promotion": False,
            }
            baseline.write_json(folder / "result.json", result)
            status.update(status="completed", phase="stopped_normal_gate", passed=False)
            persist()
            return status
        batch(public, "public", rates["gpu"])
        rows = batch(score, "score", rates["cpu"])
        from modal_pca_native_fusion_report import decision

        pairs = {
            c: {"control": r["aupro_005"]["raw"], "candidate": r["aupro_005"]["directional"]}
            for c, r in rows.items()
        }
        gate = decision({"replay_passed": True, "categories": pairs}, cfg)
        versus_scalar = sum(
            r["aupro_005"]["directional"]["all"] - r["aupro_005"]["scalar"]["all"]
            for r in rows.values()
        ) / len(rows)
        passed = gate["passes_fusion_pilot"] and versus_scalar >= 0.003
        result = {
            "status": "completed",
            "categories": rows,
            "primary_gate": gate,
            "macro_directional_minus_scalar": versus_scalar,
            "directionality_gate": versus_scalar >= 0.003,
            "passed": passed,
            "public_evaluated": True,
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
        "modal_round6_response.py",
        "modal_round6_common.py",
        "modal_directional_residual.py",
        "modal_round5_local.py",
        "modal_round5_common.py",
        "modal_local_subspaces.py",
        "modal_round4_common.py",
        "modal_round4_features.py",
        "modal_dinov3_7b_maps.py",
        "modal_streaming_moments.py",
        "modal_pca_native_fusion.py",
        "modal_pca_native_fusion_report.py",
        "ad2_e21_fusion.py",
    ]
    payload, rates, audit = make_payload(names)
    planned = (
        rates["gpu"] * (330 + 2 * 430 + 2 * 530) / 3600
        + 2 * rates["cpu"] * 630 / 3600
        + rates["controller"] * 18030 / 3600
    )
    if planned > payload["contract"]["budget_usd"] or (ROOT / "launch.json").exists():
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
    print(
        json.dumps(
            {
                "call_id": call.object_id,
                "cap_usd": payload["contract"]["budget_usd"],
                "planned_usd": planned,
            }
        )
    )
