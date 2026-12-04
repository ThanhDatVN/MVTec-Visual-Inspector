"""R27: joint-component K4 native7B PCA with a pinned H100 global control."""

from __future__ import annotations

import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round4_common import (
    attempt,
    normal_suppliers,
    pixel_image_counts,
    reserve_slots,
    summarize_counts,
)
from modal_round5_common import make_payload, paired_folder

STUDY = "round5-local"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-round5-local", image=baseline.image)


def global_fit(cat, payload, backend):
    import numpy as np
    import torch

    from inspector.utils.hashing import hash_file

    folder = paired_folder(cat, payload)
    receipt = json.loads((folder / "fit-receipt.json").read_text())
    normal = json.loads((folder / "normal.json").read_text())
    path = folder / "paired-pca.npz"
    if (
        receipt["backend"] != backend
        or normal["backend"] != backend
        or hash_file(path) != receipt["sha256"]
        or not verified(path, receipt["key"])
    ):
        raise ValueError("R25 fit/backend changed")
    with np.load(path, allow_pickle=False) as z:
        fitted = [
            [
                (
                    torch.as_tensor(z[f"raw_mean{i}"].copy(), device="cuda"),
                    torch.as_tensor(z[f"raw_basis{i}"].copy(), device="cuda"),
                )
            ]
            for i in range(2)
        ]
    return folder, normal, fitted


def smoke_compute(payload, directory):
    import time

    import numpy as np
    import torch
    from modal_dinov3_7b_maps import setup
    from modal_local_subspaces import (
        fit_centroids,
        joint_minimum,
        replay_error,
        residual_grid,
        to_quarter,
    )
    from modal_round4_features import backend_identity, prefix_features

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    model = setup(payload)
    backend = backend_identity()
    generator = torch.Generator(device="cpu").manual_seed(37)
    toy = torch.cat(
        [
            torch.randn((64, 2), generator=generator) * 0.01 + torch.tensor([40.0 * i, -40.0 * i])
            for i in range(4)
        ]
    ).to("cuda")
    _, counts = fit_centroids(toy)
    if sorted(counts) != [64] * 4:
        raise ValueError("known separated-cluster fixture failed on GPU")
    torch.cuda.reset_peak_memory_stats()
    rows = {}
    for cat in payload["contract"]["categories"]:
        _old, normal, fitted = global_fit(cat, payload, backend)
        row = normal["records"][0]
        entry = next(r for r in payload["manifests"][cat]["entries"] if r["id"] == row["id"])
        path = Path(payload["data_root"]) / cat / "data" / row["id"]
        if entry["label"] or entry["split"] != "validation" or hash_file(path) != entry["sha256"]:
            raise ValueError("smoke normal identity changed")
        torch.cuda.synchronize()
        start = time.perf_counter()
        raw, _, grid, native, padded, _ = prefix_features(model, load_image(path))
        torch.cuda.synchronize()
        forward = time.perf_counter() - start
        start = time.perf_counter()
        base = residual_grid(raw, fitted, grid)
        duplicated = residual_grid(raw, [spaces * 4 for spaces in fitted], grid)
        torch.cuda.synchronize()
        head = time.perf_counter() - start
        if not all(torch.equal(base[:, 0], duplicated[:, j]) for j in range(4)):
            raise ValueError("duplicated K4 head differs from K1")
        source = Path("/results" + payload["paired_directory"]) / row["path"]
        if hash_file(source) != row["sha256"] or not verified(source, row["key"]):
            raise ValueError("normal source map changed")
        errors = []
        with np.load(source, allow_pickle=False) as z:
            for i in range(2):
                actual = to_quarter(base[i, 0].cpu().numpy(), padded, native)
                errors.append(replay_error(actual, z[f"raw{i}"]))
        values = duplicated.cpu().numpy()
        if not np.array_equal(joint_minimum(values, [1, 1]), joint_minimum(values[:, :1], [1, 1])):
            raise ValueError("joint min geometry gate failed")
        rows[cat] = {
            "id": row["id"],
            "native": list(native),
            "grid": list(grid),
            "global_layer_replay_rms": errors,
            "forward_seconds": forward,
            "K1_plus_duplicate_K4_head_seconds": head,
            "passed": forward < 30 and head < 60,
        }
        del raw, base, duplicated, values, fitted
        torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated() / 2**30
    result = {
        "status": "completed",
        "passed": all(r["passed"] for r in rows.values()) and peak <= 73,
        "backend": backend,
        "categories": rows,
        "peak_vram_gib": peak,
        "test_images_opened": 0,
        "scope": "Backend/geometry/replay and scoring-cost gate; duplicate subspaces do not test anomaly quality",
    }
    baseline.write_json(Path(directory) / "smoke.json", result)
    baseline.results.commit()
    return {"passed": result["passed"]}


def compute(cat, split, payload, directory):
    from dataclasses import replace

    import cv2
    import numpy as np
    import torch
    from ad2_e21_fusion import p95
    from modal_dinov3_7b_maps import setup
    from modal_local_subspaces import (
        fit_centroids,
        joint_minimum,
        nearest_centroids,
        replay_error,
        residual_grid,
        to_quarter,
    )
    from modal_round4_features import backend_identity, eig_fit, prefix_features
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
    old, oldnormal, global_spaces = global_fit(cat, payload, backend)
    folder = Path(directory) / cat
    root = Path(payload["data_root"]) / cat / "data"
    entries = {e["id"]: e for e in payload["manifests"][cat]["entries"]}
    fit_key = fingerprint(
        {"payload": payload["identity"], "cat": cat, "backend": backend["identity"]}
    )
    fit_path = folder / "local-pca.npz"
    torch.cuda.reset_peak_memory_stats()
    if split == "validation":
        sampled = []
        for i, identity in enumerate(payload["normal_ids"][cat]):
            path = root / identity
            if (
                entries[identity]["split"] != "train"
                or entries[identity]["label"]
                or hash_file(path) != entries[identity]["sha256"]
            ):
                raise ValueError("fit normal identity mismatch")
            raw, _, _, _, _, _ = prefix_features(model, load_image(path))
            generator = torch.Generator(device="cpu").manual_seed(i)
            take = torch.randperm(len(raw[0]), generator=generator)[:256].to("cuda")
            sampled.append(raw[0][take].double())
            if i % 16 == 0:
                print(f"{cat}: centroid sample {i + 1}/64", flush=True)
        centers, sampled_counts = fit_centroids(torch.cat(sampled))
        del sampled, raw
        moments = [[None] * 4 for _ in range(2)]
        coverage = [0] * 4
        for i, identity in enumerate(payload["normal_ids"][cat]):
            path = root / identity
            if hash_file(path) != entries[identity]["sha256"]:
                raise ValueError("second-pass normal RGB changed")
            raw, _, _, _, _, _ = prefix_features(model, load_image(path))
            labels = nearest_centroids(raw[0], centers)
            for k in range(4):
                selected = labels == k
                if not bool(selected.any()):
                    continue
                coverage[k] += 1
                for li in range(2):
                    moments[li][k] = merge_moments(moments[li][k], raw[li][selected].double())
            if i % 16 == 0:
                print(f"{cat}: all-patch local moments {i + 1}/64", flush=True)
        if min(coverage) < 8 or any(m is None or m[0] < 4097 for layer in moments for m in layer):
            raise ValueError("component coverage/token gate failed")
        fitted, arrays, checks = [[], []], {"centers": centers.cpu().numpy()}, [[], []]
        for li in range(2):
            for k in range(4):
                mean, basis, _, check = eig_fit(moments[li][k])
                fitted[li].append((mean, basis))
                checks[li].append(check)
                arrays.update(
                    {f"mean{li}_{k}": mean.cpu().numpy(), f"basis{li}_{k}": basis.cpu().numpy()}
                )
        save_npz(fit_path, arrays, fit_key)
        baseline.write_json(
            folder / "fit-receipt.json",
            {
                "status": "completed",
                "key": fit_key,
                "sha256": hash_file(fit_path),
                "backend": backend,
                "checks": checks,
                "sampled_counts": sampled_counts,
                "original_image_coverage": coverage,
                "normal_originals": 64,
                "test_images_opened": 0,
            },
        )
        baseline.results.commit()
        del moments, arrays, raw, centers, labels
        torch.cuda.empty_cache()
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
            raise ValueError("local fit/backend changed")
        with np.load(fit_path, allow_pickle=False) as z:
            fitted = [
                [
                    (
                        torch.as_tensor(z[f"mean{li}_{k}"].copy(), device="cuda"),
                        torch.as_tensor(z[f"basis{li}_{k}"].copy(), device="cuda"),
                    )
                    for k in range(4)
                ]
                for li in range(2)
            ]
    source_rows = (
        oldnormal["records"]
        if split == "validation"
        else json.loads((old / "inference.json").read_text())["records"]
    )
    source_rows = {r["id"]: r for r in source_rows}
    samples = list(discover_split(root, cat, split, layout="mvtec_ad2"))
    if {s.rel_id(root) for s in samples} != set(source_rows) or (
        split == "validation" and any(s.label for s in samples)
    ):
        raise ValueError("query identity/normal split changed")
    records, calibration, replay = [], [[], []], []
    for i, sample in enumerate(samples):
        identity = sample.rel_id(root)
        if (
            entries[identity]["split"] != split
            or hash_file(sample.image_path) != entries[identity]["sha256"]
        ):
            raise ValueError("query RGB changed")
        raw, _, grid, native, padded, _ = prefix_features(model, load_image(sample.image_path))
        local = residual_grid(raw, fitted, grid).cpu().numpy()
        global_residual = residual_grid(raw, global_spaces, grid).cpu().numpy()
        global_maps = [to_quarter(global_residual[li, 0], padded, native) for li in range(2)]
        source_row = source_rows[identity]
        source = Path("/results" + payload["paired_directory"]) / source_row["path"]
        if hash_file(source) != source_row["sha256"] or not verified(source, source_row["key"]):
            raise ValueError("R25 source map changed")
        if list(native) != source_row["native"] or int(sample.label) != source_row["label"]:
            raise ValueError("source geometry/label mismatch")
        with np.load(source, allow_pickle=False) as z:
            if split == "validation":
                errors = [replay_error(global_maps[li], z[f"raw{li}"]) for li in range(2)]
                arrays = {"residuals": local}
                for li in range(2):
                    calibration[li].append(to_quarter(local[li].min(0), padded, native))
            else:
                global_map = (
                    (
                        global_maps[0] / oldnormal["p95"]["raw"]["layers"][0]
                        + global_maps[1] / oldnormal["p95"]["raw"]["layers"][1]
                    )
                    / 2
                    / oldnormal["p95"]["raw"]["aggregate"]
                ).astype(np.float32)
                errors = [replay_error(global_map, z["raw"])]
                arrays = {
                    "local": to_quarter(joint_minimum(local, normal["layer_p95"]), padded, native)
                    / normal["aggregate_p95"]
                }
        replay.append(max(errors))
        path = folder / split / (fingerprint(identity)[:24] + ".npz")
        key = fingerprint({"fit": fit_key, "id": identity, "split": split})
        save_npz(path, arrays, key)
        records.append(
            {
                "id": identity,
                "native": list(native),
                "padded": list(padded),
                "label": int(sample.label),
                "path": path.relative_to(Path(directory)).as_posix(),
                "key": key,
                "sha256": hash_file(path),
            }
        )
        if i % 16 == 15:
            baseline.results.commit()
        if i % 32 == 0:
            print(f"{cat}/{split}: joint K4 map {i + 1}/{len(samples)}", flush=True)
    result = {
        "status": "completed",
        "records": records,
        "backend": backend,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
        "max_global_replay_rms": max(replay),
    }
    if split == "validation":
        meta, suppliers, oldcal = normal_suppliers(cat, payload)
        if meta.ids != [r["id"] for r in records]:
            raise ValueError("normal supplier ordering differs")
        scales = [
            p95(replace(meta, raw_maps=maps, input_sizes=list(meta.native_sizes)), 0.0)
            for maps in calibration
        ]
        combined = []
        for row in records:
            with np.load(Path(directory) / row["path"], allow_pickle=False) as z:
                combined.append(
                    to_quarter(
                        joint_minimum(z["residuals"], scales),
                        tuple(row["padded"]),
                        tuple(row["native"]),
                    )
                )
        aggregate = p95(replace(meta, raw_maps=combined, input_sizes=list(meta.native_sizes)), 0.0)
        fused = [
            r["control"] + 0.1 * np.clip(m / aggregate - 1, 0, 3) * (r["control"] >= 1)
            for r, m in zip(suppliers, combined)
        ]
        threshold = (
            p95(replace(meta, raw_maps=fused, input_sizes=list(meta.native_sizes)), 0.0) * 1.3
        )
        result.update(
            passed=bool(
                all(np.isfinite(v) and v > 0 for v in [*scales, aggregate, threshold])
                and result["peak_vram_gib"] <= 73
            ),
            layer_p95=scales,
            aggregate_p95=aggregate,
            mask_threshold=threshold,
            rule=oldcal["rule"],
            test_images_opened=0,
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
    from PIL import Image

    from inspector.models.base import postprocess_map
    from inspector.postproc.binarize import MaskRule
    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    base = Path("/results" + payload["reference_directory"])
    if hash_file(base / "result.json") != payload["reference_sha256"]:
        raise ValueError("R20 result changed")
    old = json.loads((base / cat / "evaluation.json").read_text())
    paired = paired_folder(cat, payload)
    expected_control = json.loads((paired / "evaluation.json").read_text())
    oldnormal = json.loads((paired / "normal.json").read_text())
    folder = Path(directory) / cat
    normal = json.loads((folder / "normal.json").read_text())
    source = {r["id"]: r for r in json.loads((folder / "inference.json").read_text())["records"]}
    global_rows = {
        r["id"]: r for r in json.loads((paired / "inference.json").read_text())["records"]
    }
    records = old["records"]
    if set(source) != set(global_rows) or set(source) != {r["id"] for r in records}:
        raise ValueError("candidate/control ID mismatch")
    expected = {
        r["id"]: r for r in payload["manifests"][cat]["entries"] if r["split"] == "test_public"
    }
    acc = {a: accumulators(records) for a in ("B", "global", "local")}
    counts = {
        a: {s: np.zeros(7, np.int64) for s in ("all", "regular", "shift")}
        for a in ("global", "local")
    }
    rule = MaskRule(**normal["rule"])
    paired_counts = []
    for i, row in enumerate(records):
        nr, gr = source[row["id"]], global_rows[row["id"]]
        locations = (
            (base / row["path"], row),
            (Path(directory) / nr["path"], nr),
            (Path("/results" + payload["paired_directory"]) / gr["path"], gr),
        )
        for path, receipt in locations:
            if hash_file(path) != receipt["sha256"] or not verified(path, receipt["key"]):
                raise ValueError("public map SHA changed")
        with np.load(locations[0][0], allow_pickle=False) as z:
            b = z["control"].copy()
        with np.load(locations[1][0], allow_pickle=False) as z:
            local_map = z["local"].copy()
        with np.load(locations[2][0], allow_pickle=False) as z:
            global_map = z["raw"].copy()
        maps = {
            "B": b,
            "global": b + 0.1 * np.clip(global_map - 1, 0, 3) * (b >= 1),
            "local": b + 0.1 * np.clip(local_map - 1, 0, 3) * (b >= 1),
        }
        for name, values in maps.items():
            add_scores(acc[name], values, row, expected)
        size = tuple(row["native"])
        if row["mask"]:
            with Image.open(row["mask"]) as image:
                truth = np.asarray(image.convert("L")) > 0
        else:
            truth = np.zeros((size[1], size[0]), bool)
        pair = []
        for arm, threshold in (
            ("global", oldnormal["mask_thresholds"]["raw"]),
            ("local", normal["mask_threshold"]),
        ):
            native = postprocess_map(maps[arm], input_size=size, native_size=size, sigma=0.0)
            value = pixel_image_counts(rule.apply(native, threshold), truth, row["label"])
            pair.append(value.tolist())
            for subset in ("all", "regular" if row["id"].endswith("_regular.png") else "shift"):
                counts[arm][subset] += value
        paired_counts.append(pair)
        if i % 40 == 0:
            print(f"{cat}: K4 versus frozen global metrics {i + 1}/{len(records)}", flush=True)
    metrics = {name: finish(a) for name, a in acc.items()}
    masks = {a: {s: summarize_counts(v) for s, v in groups.items()} for a, groups in counts.items()}
    for subset in ("all", "regular", "shift"):
        if (
            abs(metrics["B"][subset] - old["aupro_005"]["control"][subset]) > 1e-10
            or abs(metrics["global"][subset] - expected_control["aupro_005"]["Fraw"][subset])
            > 1e-10
        ):
            raise ValueError("frozen B/global AU-PRO replay failed")
        if masks["global"][subset] != expected_control["masks"]["raw"][subset]:
            raise ValueError("global mask-count replay failed")
    result = {
        "aupro_005": metrics,
        "masks": masks,
        "control_replay_passed": True,
        "paired_counts": {
            "ids": [r["id"] for r in records],
            "labels": [r["label"] for r in records],
            "counts": paired_counts,
        },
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
    slots = [("controller", 18000, rates["controller"]), ("smoke", 300, rates["gpu"])]
    slots += [(c + "-normal", 600, rates["gpu"]) for c in cfg["categories"]]
    slots += [(c + "-public", 600, rates["gpu"]) for c in cfg["categories"]]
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
        persist()
        probe = smoke.remote(payload, directory, rates["gpu"])
        baseline.results.reload()
        if not probe["passed"]:
            raise ValueError("smoke failed")
        normals = batch(normal, "normal", rates["gpu"])
        if not all(n["passed"] for n in normals.values()):
            status.update(status="completed", phase="stopped_normal_gate")
            persist()
            return status
        batch(public, "public", rates["gpu"])
        rows = batch(score, "score", rates["cpu"])
        from modal_mask_statistics import paired_object_bootstrap
        from modal_pca_native_fusion_report import decision

        pairs = {
            c: {"control": r["aupro_005"]["global"], "candidate": r["aupro_005"]["local"]}
            for c, r in rows.items()
        }
        gate = decision({"replay_passed": True, "categories": pairs}, cfg)
        mask_delta = {
            m: sum(
                r["masks"]["local"]["all"][m] - r["masks"]["global"]["all"][m]
                for r in rows.values()
            )
            / len(rows)
            for m in ("segf1", "classf1", "normal_image_fpr")
        }
        eligible = (
            gate["passes_fusion_pilot"]
            and mask_delta["segf1"] >= 0
            and mask_delta["classf1"] >= 0
            and mask_delta["normal_image_fpr"] <= 0
        )
        bootstrap = paired_object_bootstrap(
            {c: r["paired_counts"] for c, r in rows.items()}, resamples=10000, seed=20261204
        )
        baseline.write_json(
            folder / "result.json",
            {
                "status": "completed",
                "categories": rows,
                "primary_gate": gate,
                "mask_macro_deltas": mask_delta,
                "passes_next_stage": eligible,
                "bootstrap": bootstrap,
                "production_promotion": False,
            },
        )
        status.update(status="completed", phase="result", passed=eligible)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    names = [
        "modal_round5_local.py",
        "modal_round5_common.py",
        "modal_local_subspaces.py",
        "modal_round4_common.py",
        "modal_round4_features.py",
        "modal_dinov3_7b_maps.py",
        "modal_streaming_moments.py",
        "modal_pca_native_fusion.py",
        "modal_pca_native_fusion_report.py",
        "modal_mask_statistics.py",
        "ad2_e21_fusion.py",
    ]
    payload, rates, audit = make_payload(names)
    planned = (
        rates["gpu"] * (330 + 4 * 630) / 3600
        + 2 * rates["cpu"] * 630 / 3600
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
    print(json.dumps({"call_id": call.object_id, "cap_usd": 5, "planned_usd": planned}))
