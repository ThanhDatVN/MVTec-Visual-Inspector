"""Issue exact-file owner-scoped reads for the final CPU export, without logging URLs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import modal
from modal._utils.async_utils import synchronize_api
from modal.volume import _expected_block_lengths, _Volume
from modal_envelope_budget import projected
from modal_proto import api_pb2
from modal_round14_common import read
from modal_stage_audit import closed


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field", choices=("base", "pca", "join"), required=True)
    args = parser.parse_args()
    folder = Path("artifacts/modal/full-transfer")
    if args.field == "join":
        assert os.environ.get("MVI_MODAL_ACCOUNT") == "5"
        paths = [folder / ("native-export-" + f + "-grants.json") for f in ("base", "pca")]
        files = [row for path in paths for row in read(path)["files"]]
        assert {r["filename"] for r in files} == {"base.tar", "pca.tar"}
        (folder / "native-export-grants.json").write_text(json.dumps({"files": files}), encoding="utf-8")
        for path in paths:
            path.unlink()
        print(json.dumps({"files": len(files), "scoped_urls_logged": False}))
        return
    study = f"round44-{args.field}-private-pack"
    launch = read(Path("reports/studies/modal") / study / "launch.json")
    account = launch["payload"]["contract"]["account"]
    assert account in ((3, 4) if args.field == "base" else (2,)) and os.environ.get("MVI_MODAL_ACCOUNT") == str(account)
    stage, _ = closed(study)
    assert stage["result"]["passed"]
    archive = stage["result"]["archive"]
    row = {"filename": args.field + ".tar", "sha256": archive["sha256"], "bytes": archive["bytes"], "index_sha256": archive["index_sha256"]}
    workspace = modal.Workspace.from_context()
    gross, rates = float((await workspace.billing.summary.aio()).metered_cost), await workspace.billing.rates.aio()
    envelope = projected(account, gross)
    estimate = 3 * row["bytes"] / 2**30 * float(rates["egress_gib_cost"])
    assert estimate <= envelope["egress_hold_usd"] and envelope["projected_upper_bound_usd"] <= 30
    volume = _Volume.from_name("mvi-research-results")
    await volume.hydrate()
    response = await volume.client._stub.VolumeGetFile2(api_pb2.VolumeGetFile2Request(
        volume_id=volume.object_id, path=launch["remote_directory"] + "/" + archive["path"], client_pads_blocks=True))
    assert response.len == row["bytes"] and response.start == 0
    row["blocks"] = [{"url": url, "bytes": size} for url, size in zip(response.get_urls,
                      _expected_block_lengths(response.start, response.len, len(response.get_urls)))]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ("native-export-" + args.field + "-grants.json")).write_text(json.dumps({"files": [row]}), encoding="utf-8")
    print(json.dumps({"field": args.field, "bytes": archive["bytes"], "maximum_registered_transfer_usd": estimate, "scoped_urls_logged": False}))


if __name__ == "__main__":
    synchronize_api(main)()
