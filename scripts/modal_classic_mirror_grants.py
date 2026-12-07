"""Use the already SHA-verified account3 mirror for one bounded owner4 recovery transfer."""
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
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    stage, p = closed("round46-classic-account3")
    assert stage["result"]["passed"]
    launch = read(Path("reports/studies/modal/round46-classic-account3/launch.json"))
    row = next(r.copy() for r in p["files"] if r["lane"] == "classic")
    workspace = modal.Workspace.from_context()
    gross, rates = float((await workspace.billing.summary.aio()).metered_cost), await workspace.billing.rates.aio()
    maximum = 3 * row["bytes"] / 2**30 * float(rates["egress_gib_cost"])
    assert maximum <= 1.5 and gross + 1.5 + 2 <= 30
    volume = _Volume.from_name("mvi-research-results")
    await volume.hydrate()
    response = await volume.client._stub.VolumeGetFile2(api_pb2.VolumeGetFile2Request(
        volume_id=volume.object_id, path=launch["remote_directory"] + "/downloads/" + row["filename"], client_pads_blocks=True))
    assert response.len == row["bytes"] and response.start == 0
    row["blocks"] = [{"url": url, "bytes": size} for url, size in zip(response.get_urls,
                      _expected_block_lengths(response.start, response.len, len(response.get_urls)))]
    target = Path("artifacts/modal/full-transfer/classic-grants.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"files": [row], "source_account": 3, "source_study": "round46-classic-account3",
                                  "maximum_transfer_usd": maximum}), encoding="utf-8")
    print(json.dumps({"source_account": 3, "destination_account": 4, "maximum_transfer_usd": maximum, "scoped_urls_logged": False}))


if __name__ == "__main__":
    synchronize_api(main)()
