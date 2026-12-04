"""R25: raw versus image-CLS-centered native PCA on the same exact H100."""

from __future__ import annotations

import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round4_common import (
    attempt,
    make_payload,
    normal_suppliers,
    pixel_image_counts,
    reserve_slots,
    summarize_counts,
)

app = modal.App("mvi-round4-cls", image=baseline.image)
STUDY = "round4-cls"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY


def smoke_compute(payload, directory):
    import numpy as np
    import torch
    from modal_dinov3_7b_maps import features, setup
    from modal_round4_features import backend_identity, prefix_features

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    model = setup(payload)
    backend = backend_identity()
    rows = {}
    torch.cuda.reset_peak_memory_stats()
    for cat in payload["contract"]["categories"]:
        identity = payload["normal_ids"][cat][0]
        entry = next(r for r in payload["manifests"][cat]["entries"] if r["id"] == identity)
        path = Path(payload["data_root"]) / cat / "data" / identity
        if entry["label"] or hash_file(path) != entry["sha256"]:
            raise ValueError("smoke normal RGB changed")
        image = load_image(path)
        old, old_grid, _, _ = features(model, image)
        raw, cls, grid, native, padded, npt = prefix_features(model, image)
        parity = [float((a.float() - b.float()).abs().max()) for a, b in zip(old, raw)]
        if grid != old_grid or max(parity) != 0:
            raise ValueError("prefix extraction altered raw patches")
        diagnostics = []
        for gain in (0.8, 1.2):
            changed = np.rint(np.clip(image.astype(np.float32) * gain, 0, 255)).astype(np.uint8)
            q, c, _, _, _, _ = prefix_features(model, changed)
            values = []
            for a, ac, b, bc in zip(raw, cls, q, c):
                a, ac, b, bc = a.double(), ac.double(), b.double(), bc.double()
                raw_rms = float(
                    (b - a).square().mean().sqrt() / a.square().mean().sqrt().clamp_min(1e-12)
                )
                cls_rms = float(
                    ((b - bc) - (a - ac)).square().mean().sqrt()
                    / (a - ac).square().mean().sqrt().clamp_min(1e-12)
                )
                values.append({"raw_relative_rms": raw_rms, "cls_relative_rms": cls_rms})
            diagnostics.append({"gain": gain, "layers": values})
            del q, c, changed
        local = image.copy()
        h, w = image.shape[:2]
        y0, y1, x0, x1 = int(0.4 * h), int(0.6 * h), int(0.4 * w), int(0.6 * w)
        local[y0:y1, x0:x1] = np.rint(local[y0:y1, x0:x1].astype(np.float32) * 0.75).astype(
            np.uint8
        )
        q, c, _, _, _, _ = prefix_features(model, local)
        yy = (torch.arange(grid[1], device="cuda") + 0.5) * 16
        xx = (torch.arange(grid[0], device="cuda") + 0.5) * 16
        inside = (
            (yy[:, None] >= y0) & (yy[:, None] < y1) & (xx[None] >= x0) & (xx[None] < x1)
        ).flatten()
        local_checks = []
        for a, ac, b, bc in zip(raw, cls, q, c):
            dr = b.double() - a.double()
            dc = dr - (bc.double() - ac.double())
            local_checks.append(
                {
                    "raw_inside_rms": float(dr[inside].square().mean().sqrt()),
                    "cls_inside_rms": float(dc[inside].square().mean().sqrt()),
                    "raw_outside_rms": float(dr[~inside].square().mean().sqrt()),
                    "cls_outside_rms": float(dc[~inside].square().mean().sqrt()),
                }
            )
        finite = all(
            bool(torch.isfinite(a).all()) and float(a.float().std()) > 0 for a in raw + cls
        )
        rows[cat] = {
            "id": identity,
            "native": list(native),
            "padded": list(padded),
            "grid": list(grid),
            "prefix_tokens": npt,
            "raw_prefix_max_error": parity,
            "finite": finite,
            "gain_diagnostics": diagnostics,
            "local_contrast_diagnostics": local_checks,
        }
        del image, old, raw, cls, q, c, local
        torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated() / 2**30
    result = {
        "status": "completed",
        "passed": all(r["finite"] for r in rows.values()) and peak <= 73,
        "backend": backend,
        "categories": rows,
        "peak_vram_gib": peak,
        "test_images_opened": 0,
        "scope": "Numerical/geometry gate; gain/local diagnostics do not select a model or predict anomaly quality",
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
    from modal_round4_features import backend_identity, eig_fit, paired_maps, prefix_features
    from modal_streaming_moments import merge_moments

    from inspector.data import discover_split
    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    baseline.data.reload()
    model = setup(payload)
    backend = backend_identity()
    smoke = json.loads((Path(directory) / "smoke.json").read_text())
    if not smoke["passed"] or backend != smoke["backend"]:
        raise ValueError("numerical backend or smoke gate mismatch")
    folder = Path(directory) / cat
    root = Path(payload["data_root"]) / cat / "data"
    entries = {r["id"]: r for r in payload["manifests"][cat]["entries"]}
    fit_key = fingerprint(
        {"payload": payload["identity"], "cat": cat, "backend": backend["identity"]}
    )
    fit_path = folder / "paired-pca.npz"
    fitted = {"raw": [], "cls": []}
    torch.cuda.reset_peak_memory_stats()
    if split == "validation":
        moments = {arm: [None, None] for arm in fitted}
        for i, identity in enumerate(payload["normal_ids"][cat]):
            row = entries[identity]
            path = root / identity
            if row["split"] != "train" or row["label"] or hash_file(path) != row["sha256"]:
                raise ValueError("normal fit identity mismatch")
            raw, cls, _, _, _, _ = prefix_features(model, load_image(path))
            for li, tokens in enumerate(raw):
                q = tokens.double()
                moments["raw"][li] = merge_moments(moments["raw"][li], q)
                moments["cls"][li] = merge_moments(moments["cls"][li], q - cls[li].double())
            del raw, cls, q
            if i % 16 == 0:
                print(f"{cat}: paired raw/CLS normal fit {i + 1}/64", flush=True)
        arrays, checks = {}, {}
        for arm in fitted:
            checks[arm] = []
            for li, moment in enumerate(moments[arm]):
                mean, basis, values, check = eig_fit(moment)
                fitted[arm].append((mean, basis))
                arrays.update(
                    {
                        arm + f"_mean{li}": mean.cpu().numpy(),
                        arm + f"_basis{li}": basis.cpu().numpy(),
                        arm + f"_values{li}": values.cpu().numpy(),
                    }
                )
                checks[arm].append(check)
        save_npz(fit_path, arrays, fit_key)
        baseline.write_json(
            folder / "fit-receipt.json",
            {
                "key": fit_key,
                "sha256": hash_file(fit_path),
                "checks": checks,
                "backend": backend,
                "normal_originals": 64,
                "test_images_opened": 0,
            },
        )
        baseline.results.commit()
        del moments, arrays, moment, values
        torch.cuda.empty_cache()
    else:
        if not all(
            json.loads((Path(directory) / c / "normal.json").read_text())["passed"]
            for c in payload["contract"]["categories"]
        ):
            raise ValueError("all-category normal gates required")
        fit = json.loads((folder / "fit-receipt.json").read_text())
        if (
            fit["backend"] != backend
            or hash_file(fit_path) != fit["sha256"]
            or not verified(fit_path, fit_key)
        ):
            raise ValueError("fit/backend identity changed")
        with np.load(fit_path, allow_pickle=False) as z:
            fitted = {
                a: [
                    (
                        torch.as_tensor(z[a + f"_mean{i}"].copy(), device="cuda"),
                        torch.as_tensor(z[a + f"_basis{i}"].copy(), device="cuda"),
                    )
                    for i in range(2)
                ]
                for a in fitted
            }
        normal = json.loads((folder / "normal.json").read_text())
    samples = list(discover_split(root, cat, split, layout="mvtec_ad2"))
    if split == "validation" and any(s.label for s in samples):
        raise ValueError("calibration contains anomalies")
    records, calibration = [], {a: [[], []] for a in fitted}
    for i, sample in enumerate(samples):
        identity = sample.rel_id(root)
        if (
            entries[identity]["split"] != split
            or hash_file(sample.image_path) != entries[identity]["sha256"]
        ):
            raise ValueError("query RGB/identity changed")
        maps, native = paired_maps(model, load_image(sample.image_path), fitted)
        if split == "validation":
            arrays = {a + str(li): m for a, layers in maps.items() for li, m in enumerate(layers)}
            for arm in fitted:
                for li, m in enumerate(maps[arm]):
                    calibration[arm][li].append(m)
        else:
            arrays = {
                a: (
                    (
                        (
                            maps[a][0] / normal["p95"][a]["layers"][0]
                            + maps[a][1] / normal["p95"][a]["layers"][1]
                        )
                        / 2
                    )
                    / normal["p95"][a]["aggregate"]
                ).astype(np.float32)
                for a in fitted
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
            print(f"{cat}/{split}: paired native PCA {i + 1}/{len(samples)}", flush=True)
    result = {
        "status": "completed",
        "records": records,
        "backend": backend,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    if split == "validation":
        meta, suppliers, oldcal = normal_suppliers(cat, payload)
        if meta.ids != [r["id"] for r in records]:
            raise ValueError("normal ordering differs")
        norms, thresholds = {}, {}
        for arm in fitted:
            scales = [
                p95(replace(meta, raw_maps=maps, input_sizes=list(meta.native_sizes)), 0.0)
                for maps in calibration[arm]
            ]
            combined = [(a / scales[0] + b / scales[1]) / 2 for a, b in zip(*calibration[arm])]
            aggregate = p95(
                replace(meta, raw_maps=combined, input_sizes=list(meta.native_sizes)), 0.0
            )
            norms[arm] = {"layers": scales, "aggregate": aggregate}
            fused = [
                r["control"]
                + 0.1 * np.minimum(np.maximum(m / aggregate - 1, 0), 3) * (r["control"] >= 1)
                for r, m in zip(suppliers, combined)
            ]
            thresholds[arm] = (
                p95(replace(meta, raw_maps=fused, input_sizes=list(meta.native_sizes)), 0.0) * 1.3
            )
        numbers = [v for r in norms.values() for v in [*r["layers"], r["aggregate"]]] + list(
            thresholds.values()
        )
        passed = all(np.isfinite(v) and v > 0 for v in numbers) and result["peak_vram_gib"] <= 73
        result.update(
            passed=bool(passed),
            p95=norms,
            mask_thresholds=thresholds,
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
        raise ValueError("R20 reference changed")
    old = json.loads((base / cat / "evaluation.json").read_text())
    records = old["records"]
    folder = Path(directory) / cat
    normal = json.loads((folder / "normal.json").read_text())
    source = {r["id"]: r for r in json.loads((folder / "inference.json").read_text())["records"]}
    if set(source) != {r["id"] for r in records}:
        raise ValueError("candidate/control identities differ")
    expected = {
        r["id"]: r for r in payload["manifests"][cat]["entries"] if r["split"] == "test_public"
    }
    names = ("B", "raw", "cls", "Fraw", "Fcls")
    acc = {n: accumulators(records) for n in names}
    counts = {
        a: {s: np.zeros(7, np.int64) for s in ("all", "regular", "shift")} for a in ("raw", "cls")
    }
    rule = MaskRule(**normal["rule"])
    paired = []
    for i, row in enumerate(records):
        new = source[row["id"]]
        if new["native"] != row["native"] or new["label"] != row["label"]:
            raise ValueError("query geometry/label differs")
        for path, receipt in ((base / row["path"], row), (Path(directory) / new["path"], new)):
            if hash_file(path) != receipt["sha256"] or not verified(path, receipt["key"]):
                raise ValueError("map SHA changed")
        with np.load(base / row["path"], allow_pickle=False) as z:
            b = z["control"].copy()
        with np.load(Path(directory) / new["path"], allow_pickle=False) as z:
            maps = {a: z[a].copy() for a in ("raw", "cls")}
        maps["B"] = b
        for arm in ("raw", "cls"):
            maps["F" + arm] = b + 0.1 * np.minimum(np.maximum(maps[arm] - 1, 0), 3) * (b >= 1)
        for name in names:
            add_scores(acc[name], maps[name], row, expected)
        size = tuple(row["native"])
        if row["mask"]:
            with Image.open(row["mask"]) as image:
                truth = np.asarray(image.convert("L")) > 0
        else:
            truth = np.zeros((size[1], size[0]), bool)
        values = []
        for arm in ("raw", "cls"):
            native = postprocess_map(maps["F" + arm], input_size=size, native_size=size, sigma=0.0)
            binary = rule.apply(native, normal["mask_thresholds"][arm])
            v = pixel_image_counts(binary, truth, row["label"])
            values.append(v.tolist())
            for subset in ("all", "regular" if row["id"].endswith("_regular.png") else "shift"):
                counts[arm][subset] += v
        paired.append(values)
        if i % 40 == 0:
            print(f"{cat}: raw versus CLS matched metrics {i + 1}/{len(records)}", flush=True)
    metrics = {n: finish(a) for n, a in acc.items()}
    if any(
        abs(metrics["B"][s] - old["aupro_005"]["control"][s]) > 1e-10
        for s in ("all", "regular", "shift")
    ):
        raise ValueError("frozen B metric replay failed")
    result = {
        "aupro_005": metrics,
        "masks": {
            a: {s: summarize_counts(v) for s, v in groups.items()} for a, groups in counts.items()
        },
        "A100_context": payload["reference"]["categories"][cat],
        "control_replay_passed": True,
        "paired_counts": {
            "ids": [r["id"] for r in records],
            "labels": [r["label"] for r in records],
            "counts": paired,
        },
    }
    baseline.write_json(folder / "evaluation.json", result)
    baseline.results.commit()
    return result


@app.function(
    gpu="H100!",
    cpu=4,
    memory=65536,
    timeout=180,
    volumes=baseline.mounts,
    env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    retries=0,
)
def smoke(payload, directory, hourly):
    return attempt(
        payload, directory, "smoke", 180, hourly, lambda: smoke_compute(payload, directory)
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
    slots = [("controller", 18000, rates["controller"]), ("smoke", 180, rates["gpu"])]
    slots += [(c + "-normal", 400, rates["gpu"]) for c in cfg["categories"]]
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
        for c, j in jobs.items():
            try:
                rows[c] = j.get()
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
            raise ValueError("prefix/backend smoke failed")
        normals = batch(normal, "normal", rates["gpu"])
        if not all(r["passed"] for r in normals.values()):
            status.update(status="completed", phase="stopped_normal_gate")
            persist()
            return status
        batch(public, "public", rates["gpu"])
        rows = batch(score, "score", rates["cpu"])
        from modal_mask_statistics import paired_object_bootstrap
        from modal_pca_native_fusion_report import decision

        pairs = {
            c: {"control": r["aupro_005"]["Fraw"], "candidate": r["aupro_005"]["Fcls"]}
            for c, r in rows.items()
        }
        gate = decision({"replay_passed": True, "categories": pairs}, cfg)
        mask_delta = {
            m: sum(r["masks"]["cls"]["all"][m] - r["masks"]["raw"]["all"][m] for r in rows.values())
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
        "modal_round4_cls.py",
        "modal_round4_features.py",
        "modal_round4_common.py",
        "modal_dinov3_7b_maps.py",
        "modal_streaming_moments.py",
        "modal_pca_native_fusion.py",
        "modal_pca_native_fusion_report.py",
        "modal_mask_statistics.py",
        "ad2_e21_fusion.py",
    ]
    payload, rates, audit = make_payload(STUDY, names)
    planned = (
        rates["gpu"] * (210 + 3 * 1060) / 3600
        + 3 * rates["cpu"] * 630 / 3600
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
