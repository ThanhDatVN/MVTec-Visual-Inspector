"""Read-only private PCA archive transfer and normal covariance spectrum diagnosis."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "reports/studies/modal/round9-layer-controls"
PRIVATE = ROOT / "artifacts/modal/round9-spectrum"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def download():
    import modal

    if os.environ.get("MVI_MODAL_ACCOUNT") != "3":
        raise ValueError("use selected account3 launcher")
    launch = load(FOLDER / "launch.json")
    volume = modal.Volume.from_name("mvi-research-results")
    rows = {}
    for cat in launch["payload"]["contract"]["categories"]:
        fit = load(FOLDER / cat / "fit-receipt.json")
        target = PRIVATE / cat / "pca48.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        reused = target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == fit["sha256"]
        if not reused:
            temporary = target.with_suffix(".download")
            digest = hashlib.sha256()
            with temporary.open("wb") as stream:
                for block in volume.read_file(launch["remote_directory"] + "/" + cat + "/pca48.npz"):
                    stream.write(block)
                    digest.update(block)
            if digest.hexdigest() != fit["sha256"]:
                raise ValueError("private PCA archive SHA mismatch")
            temporary.replace(target)
        rows[cat] = {"bytes": target.stat().st_size, "sha256": fit["sha256"], "reused": reused}
    (PRIVATE / "transfer.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows))


def report():
    import numpy as np

    launch = load(FOLDER / "launch.json")
    rows = {}
    for cat in launch["payload"]["contract"]["categories"]:
        fit = load(FOLDER / cat / "fit-receipt.json")
        target = PRIVATE / cat / "pca48.npz"
        assert hashlib.sha256(target.read_bytes()).hexdigest() == fit["sha256"]
        rows[cat] = {}
        with np.load(target, allow_pickle=False) as z:
            for name in ("late48", "group48"):
                rows[cat][name] = []
                for li in range(2):
                    values = z[f"{name}_values{li}"].astype(np.float64)
                    assert np.isfinite(values).all() and np.all(values >= 0) and values.sum() > 0
                    rank = int(np.searchsorted(values.cumsum() / values.sum(), 0.99)) + 1
                    assert rank == fit["checks"][name][li]["rank"]
                    rows[cat][name].append({
                        "rank_for_99pct_variance": rank,
                        "retained_variance_by_rank": {str(k): float(values[:k].sum() / values.sum()) for k in (128, 256, 512, 1024, 2048)},
                        "best_centered_affine_rank256_mse_energy_fraction": float(values[256:].sum() / values.sum()),
                    })
    result = {
        "categories": rows,
        "interpretation": "A final affine256->4096 readout has output covariance rank<=256 in real arithmetic, before BF16 rounding. Normal PCA tail energy is the optimal centered affine rank256 MSE limit, not a cosine-loss/AU-PRO bound or proof of the observed regression.",
        "scope": "Post-hoc normal-only representational-capacity diagnosis; exact SHA-verified private fit archives. No new GPU, parameter choice or public query. Archives remain ignored, not committed.",
    }
    (FOLDER.parent / "round9-spectrum.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "report"))
    args = parser.parse_args()
    (download if args.action == "download" else report)()
