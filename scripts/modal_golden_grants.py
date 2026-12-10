"""File-scoped grants for the already verified public reference archives on account4."""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal
from modal._utils.async_utils import synchronize_api
from modal.volume import _expected_block_lengths, _Volume
from modal_proto import api_pb2
from modal_round14_common import read
from report_round11 import closed


async def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    _, p = closed("round21-composition-family")
    root = Path("reports/studies/modal")
    info = p["reference_transfer"]
    transfer = read(root / "round16-reference-bridge-recovery/launch.json")["payload"]
    head = read(root / "round23-head-pack/result.json")
    files = []
    for item in transfer["files"]:
        row = {**item, "remote": info["remote_directory"] + "/" + item["filename"]}
        if item["filename"] == "reference.json":
            row["filename"] = "reference.source"
        files.append(row)
    w = modal.Workspace.from_context()
    live, billing = await w.billing.rates.aio(), await w.billing.summary.aio()
    estimate = (sum(r["bytes"] for r in files) + (2 << 20)) / 2**30 * float(live["egress_gib_cost"])
    head_bytes = head["archive"]["bytes"] + head["checkpoint"]["bytes"]
    assert estimate <= .15 and estimate + (head_bytes + (2 << 20)) / 2**30 * float(live["egress_gib_cost"]) <= 1.25
    assert float(billing.metered_cost) + 2.1 + 1.25 + 2 <= 30
    volume = _Volume.from_name("mvi-research-results")
    await volume.hydrate()
    for row in files:
        response = await volume.client._stub.VolumeGetFile2(api_pb2.VolumeGetFile2Request(
            volume_id=volume.object_id, path=row["remote"], client_pads_blocks=True))
        assert response.len == row["bytes"] and response.start == 0
        row["blocks"] = [{"url": url, "bytes": length} for url, length in zip(response.get_urls,
                         _expected_block_lengths(response.start, response.len, len(response.get_urls)))]
    path = Path("artifacts/modal/full-transfer/golden-grants.json")
    path.write_text(json.dumps({"files": files, "estimated_egress_usd": estimate}), encoding="utf-8")
    print(json.dumps({"files": len(files), "estimated_egress_usd": estimate, "scoped_urls_recorded": False}))


if __name__ == "__main__":
    synchronize_api(main)()
