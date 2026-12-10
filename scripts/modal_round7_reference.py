"""Move an exact, raw-only R25 H100 PCA reference between the owner's accounts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "artifacts/modal/round7-reference"
REPORT = ROOT / "reports/studies/modal/round7-reference"
CATS = ("sheet_metal", "wallplugs")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def download():
    import modal

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "1"
    volume = modal.Volume.from_name("mvi-research-results")
    folder = ROOT / "reports/studies/modal/round4-cls"
    launch = read(folder / "launch.json")
    for cat in CATS:
        normal = read(folder / cat / "normal.json")
        fit = read(folder / cat / "fit-receipt.json")
        files = [
            (
                f"{launch['remote_directory']}/{cat}/paired-pca.npz",
                fit["sha256"],
                "original-fit.npz",
            )
        ]
        files += [
            (launch["remote_directory"] + "/" + r["path"], r["sha256"], f"original-smoke{i}.npz")
            for i, r in enumerate(normal["records"][:2])
        ]
        for remote, digest, name in files:
            target = LOCAL / cat / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and sha(target) == digest:
                continue
            temp = target.with_suffix(".partial")
            with temp.open("wb") as stream:
                for block in volume.read_file(remote):
                    stream.write(block)
            assert sha(temp) == digest, "downloaded reference SHA differs"
            temp.replace(target)
        print(json.dumps({"downloaded": cat, "files": len(files)}), flush=True)


def prepare():
    import numpy as np

    folder = ROOT / "reports/studies/modal/round4-cls"
    result = read(folder / "result.json")
    manifest = {
        "source": "R25 exact H100 raw PCA arrays and two normal layer-map probes/category",
        "categories": {},
    }
    for cat in CATS:
        normal, fit = read(folder / cat / "normal.json"), read(folder / cat / "fit-receipt.json")
        source = LOCAL / cat / "original-fit.npz"
        assert sha(source) == fit["sha256"]
        with np.load(source, allow_pickle=False) as z:
            arrays = {
                f"raw_{name}{li}": z[f"raw_{name}{li}"].copy()
                for li in range(2)
                for name in ("mean", "basis")
            }
        target = LOCAL / cat / "raw-fit.npz"
        np.savez_compressed(target, **arrays)
        with np.load(target, allow_pickle=False) as z:
            assert all(np.array_equal(a, z[n]) for n, a in arrays.items())
        files = {"raw-fit.npz": {"sha256": sha(target), "bytes": target.stat().st_size}}
        probes = []
        for i, row in enumerate(normal["records"][:2]):
            original = LOCAL / cat / f"original-smoke{i}.npz"
            assert sha(original) == row["sha256"]
            with np.load(original, allow_pickle=False) as z:
                arrays = {f"raw{li}": z[f"raw{li}"].copy() for li in range(2)}
            path = LOCAL / cat / f"smoke{i}.npz"
            np.savez_compressed(path, **arrays)
            files[path.name] = {"sha256": sha(path), "bytes": path.stat().st_size}
            probes.append(
                {
                    "id": row["id"],
                    "native": row["native"],
                    "file": path.name,
                    "original_npz_sha256": row["sha256"],
                }
            )
        manifest["categories"][cat] = {
            "files": files,
            "probes": probes,
            "original_fit_sha256": fit["sha256"],
            "backend": fit["backend"],
            "p95": normal["p95"]["raw"],
            "expected_pca_aupro_005": result["categories"][cat]["aupro_005"]["raw"],
            "raw_arrays_copied_bit_exact": True,
        }
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "reference.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "prepared_categories": list(CATS),
                "upload_bytes": sum(
                    f["bytes"] for c in manifest["categories"].values() for f in c["files"].values()
                ),
            }
        )
    )


def upload():
    import modal

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    manifest = read(REPORT / "reference.json")
    identity = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    remote = "/round7-reference/" + identity[:20]
    volume = modal.Volume.from_name("mvi-research-results")
    try:
        existing = json.loads(b"".join(volume.read_file(remote + "/reference.json")))
    except FileNotFoundError:
        existing = None
    if existing is None:
        with volume.batch_upload() as batch:
            for cat, row in manifest["categories"].items():
                for name, info in row["files"].items():
                    path = LOCAL / cat / name
                    assert sha(path) == info["sha256"]
                    batch.put_file(path, remote + "/" + cat + "/" + name)
            batch.put_file(REPORT / "reference.json", remote + "/reference.json")
    observed = json.loads(b"".join(volume.read_file(remote + "/reference.json")))
    assert observed == manifest, "reference metadata changed"
    receipt = {
        "source_account": 1,
        "destination_account": 3,
        "remote_directory": remote,
        "reference": manifest,
        "scope": "Derived model weights and normal map probes remain private; no image RGB or credentials transferred. GPU preflight verifies each uploaded file SHA.",
    }
    (REPORT / "transfer.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"uploaded": remote, "categories": list(CATS)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "prepare", "upload"))
    action = parser.parse_args().action
    {"download": download, "prepare": prepare, "upload": upload}[action]()
