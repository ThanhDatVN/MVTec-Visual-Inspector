"""Owner-scoped exact R70 bundle reads for account4; URLs stay in ignored local state."""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal
from modal._utils.async_utils import synchronize_api
from modal.volume import _expected_block_lengths, _Volume
from modal_proto import api_pb2
from modal_round14_common import read
from modal_stage_audit import closed


async def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    study = "round70-scorer-bridge"
    stage, _ = closed(study)
    assert stage["result"]["passed"]
    launch = read(Path("reports/studies/modal") / study / "launch.json")
    cfg, archive = launch["payload"]["contract"], stage["result"]["archive"]
    workspace = modal.Workspace.from_context()
    gross, rates = float((await workspace.billing.summary.aio()).metered_cost), await workspace.billing.rates.aio()
    maximum = 3*archive["bytes"]/2**30*float(rates["egress_gib_cost"])
    assert maximum <= cfg["egress_hold_usd"] and gross + cfg["egress_hold_usd"] + cfg["retained_failed_envelope_usd"] + cfg["overhead_reserve_usd"] <= 30
    volume = _Volume.from_name("mvi-research-results")
    await volume.hydrate()
    response = await volume.client._stub.VolumeGetFile2(api_pb2.VolumeGetFile2Request(
        volume_id=volume.object_id, path=launch["remote_directory"] + "/" + archive["path"], client_pads_blocks=True))
    assert response.len == archive["bytes"] and response.start == 0
    grant = {"filename": "source.tar.gz", "sha256": archive["sha256"], "bytes": archive["bytes"],
             "blocks": [{"url": u, "bytes": n} for u, n in zip(response.get_urls,
                        _expected_block_lengths(response.start, response.len, len(response.get_urls)))]}
    path = Path("artifacts/modal/full-transfer/round70-grants.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(grant).encode())
    print(json.dumps({"bytes": archive["bytes"], "maximum_registered_egress_usd": maximum, "source_account": 3, "target_account": 4, "urls_logged": False}))


if __name__ == "__main__":
    synchronize_api(main)()
