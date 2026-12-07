"""One additional SHA-bound checkpoint read for original A100 deployment on account2."""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal
from modal._utils.async_utils import synchronize_api
from modal.volume import _expected_block_lengths, _Volume
from modal_proto import api_pb2
from report_round11 import closed


async def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    stage, _ = closed("round23-head-pack")
    assert stage["result"]["passed"]
    info = stage["result"]["checkpoint"]
    w = modal.Workspace.from_context()
    rates, billing = await w.billing.rates.aio(), await w.billing.summary.aio()
    estimate = (info["bytes"] + (2 << 20)) / 2**30 * float(rates["egress_gib_cost"])
    assert estimate <= 1.1 and float(billing.metered_cost) + 1.25 + 1.1 + 2 <= 30
    volume = _Volume.from_name("mvi-research-cache")
    await volume.hydrate()
    response = await volume.client._stub.VolumeGetFile2(api_pb2.VolumeGetFile2Request(
        volume_id=volume.object_id, path=info["checkpoint"].removeprefix("/cache"), client_pads_blocks=True))
    assert response.len == info["bytes"] and response.start == 0
    row = {"filename": info["resolved_blob_name"], "sha256": info["sha256"], "bytes": info["bytes"], "lane": "checkpoint",
           "blocks": [{"url": url, "bytes": length} for url, length in zip(response.get_urls,
                      _expected_block_lengths(response.start, response.len, len(response.get_urls)))]}
    path = Path("artifacts/modal/full-transfer/split-checkpoint-grants.json")
    path.write_text(json.dumps({"files": [row], "estimated_egress_usd": estimate}), encoding="utf-8")
    print(json.dumps({"files": 1, "estimated_egress_usd": estimate, "scoped_urls_recorded": False}))


if __name__ == "__main__":
    synchronize_api(main)()
