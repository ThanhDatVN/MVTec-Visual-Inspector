"""R28: verify an existing map/mask composition and materialize public mask files."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, verified
from modal_round4_common import attempt, pixel_image_counts, reserve_slots, summarize_counts

STUDY = "round5-outputsplit"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-round5-outputsplit", image=baseline.image)


def compute(cat, payload, directory):
    import cv2
    import numpy as np
    from PIL import Image

    from inspector.models.base import postprocess_map
    from inspector.postproc.binarize import MaskRule
    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(2)
    baseline.data.reload()
    base = Path("/results" + payload["reference_directory"])
    archive = Path("/results" + payload["component_directory"])
    if (
        hash_file(base / "result.json") != payload["reference_sha256"]
        or hash_file(archive / "result.json") != payload["component_result_sha256"]
    ):
        raise ValueError("frozen R20/R26 result changed")
    source = json.loads((base / cat / "evaluation.json").read_text())
    recorded = json.loads((archive / cat / "evaluation.json").read_text())["paired_counts"]
    controls = dict(zip(recorded["ids"], zip(recorded["labels"], recorded["counts"])))
    cal = json.loads((base / cat / "mask-calibration.json").read_text())
    rule, tau = MaskRule(**cal["rule"]), cal["thresholds"]["control"]
    expected = {
        r["id"]: r for r in payload["manifests"][cat]["entries"] if r["split"] == "test_public"
    }
    if set(controls) != set(expected) or set(controls) != {r["id"] for r in source["records"]}:
        raise ValueError("source original identities mismatch")
    counts = {s: np.zeros(7, np.int64) for s in ("all", "regular", "shift")}
    records, pairs = [], []
    for i, row in enumerate(source["records"]):
        path = base / row["path"]
        if hash_file(path) != row["sha256"] or not verified(path, row["key"]):
            raise ValueError("score/mask supplier SHA changed")
        with np.load(path, allow_pickle=False) as z:
            b = z["control"].copy()
            if z["bounded"].dtype != np.float32 or not np.isfinite(z["bounded"]).all():
                raise ValueError("invalid immutable score array")
        size = tuple(row["native"])
        native = postprocess_map(b, input_size=size, native_size=size, sigma=0.0)
        binary = rule.apply(native, tau)
        out = Path(directory) / "masks" / cat / (fingerprint(row["id"])[:24] + ".png")
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(binary.astype(np.uint8) * 255).save(out)
        with Image.open(out) as image:
            stored = np.asarray(image)
        if stored.dtype != np.uint8 or not np.array_equal(stored, binary.astype(np.uint8) * 255):
            raise ValueError("binary PNG readback differs")
        if row["mask"]:
            if hash_file(row["mask"]) != expected[row["id"]]["mask_sha256"]:
                raise ValueError("GT SHA changed")
            with Image.open(row["mask"]) as image:
                truth = np.asarray(image.convert("L")) > 0
        else:
            truth = np.zeros(binary.shape, bool)
        value = pixel_image_counts(stored > 0, truth, row["label"])
        label, previous = controls[row["id"]]
        if label != row["label"]:
            raise ValueError("paired label changed")
        pairs.append([previous[0], value.tolist()])
        for subset in ("all", "regular" if row["id"].endswith("_regular.png") else "shift"):
            counts[subset] += value
        records.append(
            {
                "id": row["id"],
                "native": row["native"],
                "label": row["label"],
                "score_npz": str(path),
                "score_array": "bounded",
                "score_npz_sha256": row["sha256"],
                "mask_png": out.relative_to(Path(directory)).as_posix(),
                "mask_png_sha256": hash_file(out),
            }
        )
        if i % 32 == 31:
            baseline.results.commit()
    metrics = {s: summarize_counts(v) for s, v in counts.items()}
    if metrics != source["masks"]["control"]:
        raise ValueError("B mask metrics/counts did not replay exactly")
    result = {
        "status": "completed",
        "records": records,
        "masks": metrics,
        "aupro_005_inherited": source["aupro_005"]["bounded"],
        "exact_mask_replay": True,
        "score_arrays_unchanged": True,
        "png_readback_exact": True,
        "paired_counts": {
            "ids": [r["id"] for r in source["records"]],
            "labels": [r["label"] for r in source["records"]],
            "counts": pairs,
        },
    }
    baseline.write_json(Path(directory) / cat / "evaluation.json", result)
    baseline.results.commit()
    return result


@app.function(
    cpu=2,
    memory=8192,
    timeout=600,
    volumes=baseline.mounts,
    min_containers=0,
    max_containers=2,
    scaledown_window=2,
    retries=0,
)
def package(cat, payload, directory, hourly):
    return attempt(
        payload, directory, cat + "-package", 600, hourly, lambda: compute(cat, payload, directory)
    )


@app.function(
    cpu=0.125,
    memory=512,
    timeout=6000,
    volumes=baseline.mounts,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    retries=0,
)
def pipeline(payload, directory, rates):
    cats, folder = payload["contract"]["categories"], Path(directory)
    reserve_slots(
        payload,
        directory,
        [("controller", 6000, rates["controller"])]
        + [(c + "-package", 600, rates["cpu"]) for c in cats],
    )
    status, calls = {"status": "running", "phase": "package"}, {}
    try:
        baseline.write_json(folder / "status.json", status)
        jobs = {c: package.spawn(c, payload, directory, rates["cpu"]) for c in cats}
        calls = {c + "-package": j.object_id for c, j in jobs.items()}
        baseline.write_json(folder / "calls.json", calls)
        baseline.results.commit()
        rows, errors = {}, []
        for c, job in jobs.items():
            try:
                rows[c] = job.get()
            except Exception as exc:
                errors.append(c + ": " + str(exc)[:300])
        baseline.results.reload()
        if errors:
            raise RuntimeError("; ".join(errors))
        from modal_mask_statistics import paired_object_bootstrap

        bootstrap = paired_object_bootstrap(
            {c: r["paired_counts"] for c, r in rows.items()}, resamples=10000, seed=20261204
        )
        macro = {
            m: sum(r["masks"]["all"][m] for r in rows.values()) / len(rows)
            for m in ("segf1", "classf1", "normal_image_fpr")
        }
        result = {
            "status": "completed",
            "categories": rows,
            "macro_masks": macro,
            "macro_aupro_005_inherited": sum(r["aupro_005_inherited"]["all"] for r in rows.values())
            / len(rows),
            "bootstrap": bootstrap,
            "verification_passed": True,
            "scope": "Verified deterministic assembly of already-scored outputs; not a new scorer evaluation or independent confirmation",
            "production_promotion": False,
        }
        baseline.write_json(folder / "result.json", result)
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    baseline.write_json(folder / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    if os.environ.get("MVI_MODAL_ACCOUNT") != "1" or (ROOT / "launch.json").exists():
        raise ValueError("wrong account or existing launch")
    root = baseline.REPO / "reports/studies/modal"
    cfg = json.loads(
        (baseline.REPO / "configs/experiments/modal/round5-outputsplit-v1.json").read_text()
    )
    if cfg["budget_usd"] != 0.4:
        raise ValueError("unregistered cap")
    eight = json.loads((root / "round3-eight/launch.json").read_text())
    component = json.loads((root / "round4-component-mass/launch.json").read_text())
    active = json.loads((root / "round5-local/launch.json").read_text())
    for name in ("round3-eight", "round4-component-mass"):
        final = json.loads((root / name / "final-billing-and-apps.json").read_text())
        if final["root_call"]["status"] != "completed" or not all(final["source_checks"].values()):
            raise ValueError("reference completion audit required")
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    origin = active["budget_guard"]["gross_before_usd"]
    envelope = origin + active["payload"]["contract"]["budget_usd"] + cfg["budget_usd"] + 1
    if envelope > 25 or gross + cfg["budget_usd"] + 1 > 25:
        raise ValueError("combined Round5 envelope/account guard exceeded")
    names = ["modal_round5_outputsplit.py", "modal_round4_common.py", "modal_mask_statistics.py"]
    payload = {
        "contract": cfg,
        "reference_directory": eight["remote_directory"],
        "reference_sha256": hashlib.sha256(
            (root / "round3-eight/result.json").read_bytes()
        ).hexdigest(),
        "component_directory": component["remote_directory"],
        "component_result_sha256": hashlib.sha256(
            (root / "round4-component-mass/result.json").read_bytes()
        ).hexdigest(),
        "manifests": eight["payload"]["manifests"],
        "sources": {
            n: hashlib.sha256((baseline.REPO / "scripts" / n).read_bytes()).hexdigest()
            for n in names
        },
    }
    payload["identity"] = fingerprint(payload)
    live = workspace.billing.rates()
    rates = {
        "cpu": 2 * float(live["cpu_hour_cost"]) + 8 * float(live["mem_gib_hour_cost"]),
        "controller": 0.125 * float(live["cpu_hour_cost"]) + 0.5 * float(live["mem_gib_hour_cost"]),
    }
    planned = rates["cpu"] * 8 * 630 / 3600 + rates["controller"] * 6030 / 3600
    if planned > cfg["budget_usd"]:
        raise ValueError("planned reservations exceed cap")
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
            "budget_guard": {
                "gross_at_origin_usd": origin,
                "gross_now_usd": gross,
                "R27_cap_usd": 5,
                "R28_cap_usd": 0.4,
                "unmetered_reserve_usd": 1,
                "combined_envelope_usd": envelope,
                "main_cap_usd": 25,
            },
        },
    )
    print(
        json.dumps(
            {"call_id": call.object_id, "planned_usd": planned, "cap_usd": cfg["budget_usd"]}
        )
    )
