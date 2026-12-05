"""Private seed0 references and public-only local data to the owner's account4."""
from __future__ import annotations

import argparse
import json
import os
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from modal_round14_common import STUDIES, closed, read, sha

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "artifacts/modal/round14-assets"
REPORT = STUDIES / "round14-assets"


def download():
    import modal

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    egress = float(workspace.billing.rates()["egress_gib_cost"])
    assert gross + .05 + 2 <= 25 and 600_000_000 / 2**30 * egress <= .05
    fit, _ = closed("round13-four-head-fit")
    screen, metrics = closed("round13-four-head-screen", must_pass=False)
    v = modal.Volume.from_name("mvi-research-results")
    cats = {}
    for cat in fit["payload"]["contract"]["categories"]:
        f = read(STUDIES / "round13-four-head-fit" / cat / "fit-receipt.json")
        normal = read(STUDIES / "round13-four-head-screen" / cat / "normal.json")
        files = [{"path": "weights/" + cat + "/weights.npz", "remote": fit["remote_directory"] + "/" + cat + "/weights.npz",
                  "sha256": f["sha256"], "key": f["key"]}]
        files += [{"path": "normal/" + r["path"], "remote": screen["remote_directory"] + "/" + r["path"],
                   "sha256": r["sha256"], "key": r["key"]} for r in normal["records"]]
        cats[cat] = {"files": files, "fit_receipt": f, "normal": normal,
                      "expected_metrics": {a: metrics["categories"][cat]["aupro_005"][a] for a in ("mean_std", "mean_hm")}}

    def fetch(row):
        dest = LOCAL / row["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or sha(dest) != row["sha256"]:
            temp = dest.with_suffix(".partial")
            with temp.open("wb") as stream:
                for block in v.read_file(row["remote"]):
                    stream.write(block)
            assert sha(temp) == row["sha256"]
            temp.replace(dest)
        marker = dest.with_suffix(".json")
        marker.write_bytes(b"".join(v.read_file(str(Path(row["remote"]).with_suffix(".json")).replace("\\", "/"))))
        assert read(marker) == {"cache_key": row["key"], "sha256": row["sha256"]}
        return dest.stat().st_size

    with ThreadPoolExecutor(max_workers=8) as pool:
        size = sum(pool.map(fetch, [r for c in cats.values() for r in c["files"]]))
    assert size < 600_000_000
    REPORT.mkdir(parents=True, exist_ok=True)
    reference = {"source_account": 3, "categories": cats, "total_blob_bytes": size,
                 "transport_guard": {"gross_before_usd": gross, "egress_gib_usd": egress, "maximum_egress_usd": .05,
                                     "estimated_blob_egress_usd": size / 2**30 * egress, "scope": "Transfer estimate, not invoice; local reference/marker bytes are small overhead"},
                 "source_closed_apps": [read(STUDIES / n / "closeout.json")["owned_app_info"] for n in ("round13-four-head-fit", "round13-four-head-screen")]}
    (REPORT / "reference.json").write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"reference_bytes": size, "source_closed_and_hash_verified": True}))


def pack():
    p = read(STUDIES / "round13-four-head-screen/launch.json")["payload"]
    source = ROOT / "data/raw/mvtec_ad2"
    LOCAL.mkdir(parents=True, exist_ok=True)
    rows = []
    with tarfile.open(LOCAL / "public-data.tar", "w") as tar:
        for cat, manifest in p["manifests"].items():
            required = set(p["normal_ids"][cat] + p["normal_order"][cat] + p["public_order"][cat])
            for row in manifest["entries"]:
                if row["id"] not in required:
                    continue
                assert row["split"] in ("train", "validation", "test_public")
                for k, digest in (("id", "sha256"), ("mask", "mask_sha256")):
                    if row[k]:
                        path = source / row[k]
                        assert sha(path) == row[digest]
                        name = cat + "/data/" + row[k]
                        tar.add(path, arcname=name, recursive=False)
                        rows.append({"path": name, "sha256": row[digest], "bytes": path.stat().st_size})
    path = LOCAL / "public-data.tar"
    assert path.stat().st_size < 1_500_000_000
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "data.json").write_text(json.dumps({"sha256": sha(path), "bytes": path.stat().st_size, "files": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"packed_public_files": len(rows), "bytes": path.stat().st_size}))


def upload():
    import modal

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    reference, data = read(REPORT / "reference.json"), read(REPORT / "data.json")
    digest = sha(REPORT / "reference.json")
    remote = "/round14-assets/" + digest[:20]
    results = modal.Volume.from_name("mvi-research-results")
    with results.batch_upload() as batch:
        for cat in reference["categories"].values():
            for row in cat["files"]:
                path = LOCAL / row["path"]
                assert sha(path) == row["sha256"]
                batch.put_file(path, remote + "/" + row["path"])
                batch.put_file(path.with_suffix(".json"), remote + "/" + str(Path(row["path"]).with_suffix(".json")).replace("\\", "/"))
        batch.put_file(REPORT / "reference.json", remote + "/reference.json")
    assert b"".join(results.read_file(remote + "/reference.json")) == (REPORT / "reference.json").read_bytes()
    archive = LOCAL / "public-data.tar"
    assert sha(archive) == data["sha256"]
    data_volume = modal.Volume.from_name("mvi-research-data")
    with data_volume.batch_upload() as batch:
        batch.put_file(archive, "/round14-assets/public-data.tar")
    out = {"source_account": 3, "destination_account": 4, "remote_directory": remote, "reference_sha256": digest,
           "archive": {"path": "/data/round14-assets/public-data.tar", **data},
           "scope": "Private owner-to-owner references and public-only manifest-verified images; no credentials/private test inputs"}
    (REPORT / "transfer.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"uploaded_reference": remote, "data_bytes": data["bytes"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "pack", "upload"))
    {"download": download, "pack": pack, "upload": upload}[parser.parse_args().action]()
