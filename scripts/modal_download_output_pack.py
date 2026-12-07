"""Download one observed output archive with scoped bounded blocks and exact SHA readback."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import modal
from modal._utils.async_utils import synchronize_api
from modal.volume import _expected_block_lengths, _Volume
from modal_bundle_io import unpack_indexed
from modal_local_blocks import download
from modal_open_budget import remaining
from modal_proto import api_pb2
from modal_round14_common import read


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--account", type=int, required=True)
    args = parser.parse_args()
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(args.account)
    folder = Path("reports/studies/modal") / args.study
    result, launch = read(folder / "result.json"), read(folder / "launch.json")
    assert result["passed"] and launch["payload"]["contract"]["account"] == args.account
    row = result["archive"]
    w = modal.Workspace.from_context()
    gross, rates = float((await w.billing.summary.aio()).metered_cost), await w.billing.rates.aio()
    estimate = row["bytes"] / 2**30 * float(rates["egress_gib_cost"])
    holds = sum(remaining(s, args.account) for s in ("round41-mining-private", "round41-pca-private", "round51-proxy-private"))
    assert 3 * estimate <= launch["payload"]["contract"]["egress_hold_usd"] and gross + holds + 3 * estimate + 2 <= 30
    volume = _Volume.from_name("mvi-research-results")
    await volume.hydrate()
    response = await volume.client._stub.VolumeGetFile2(api_pb2.VolumeGetFile2Request(
        volume_id=volume.object_id, path=launch["remote_directory"] + "/" + row["path"], client_pads_blocks=True))
    assert response.len == row["bytes"] and response.start == 0
    public = {"filename": "outputs.tar", "sha256": row["sha256"], "bytes": row["bytes"]}
    grant = {**public, "blocks": [{"url": url, "bytes": size} for url, size in zip(response.get_urls,
             _expected_block_lengths(response.start, response.len, len(response.get_urls)))]}
    target = Path("artifacts/modal/output-packs") / args.study
    await download(public, grant, target)
    index = unpack_indexed(target / "outputs.tar", target / "extracted", row["index_sha256"])
    assert index["images"] == row["images"] and index["model_identity"] == result["model_identity"]
    print({"study": args.study, "images": row["images"], "sha256": row["sha256"], "estimated_egress_usd": estimate})


if __name__ == "__main__":
    synchronize_api(main)()
