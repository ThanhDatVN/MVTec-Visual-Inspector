"""Produce ephemeral, file-scoped download grants; never publish URLs or tokens."""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal
from modal._utils.async_utils import synchronize_api
from modal.volume import _expected_block_lengths, _Volume
from modal_proto import api_pb2
from modal_round14_common import read, sha


async def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "1"
    root = Path("reports/studies/modal")
    result = read(root / "round16-reference-pack/result.json")
    assert result["passed"]
    pack = read(root / "round16-reference-pack/launch.json")["remote_directory"]
    w = modal.Workspace.from_context()
    rates = await w.billing.rates.aio()
    billing = await w.billing.summary.aio()
    rate, gross = float(rates["egress_gib_cost"]), float(billing.metered_cost)
    source = Path("artifacts/modal/round16-reference/reference.json")
    files = [{**r, "filename": r["path"], "remote": pack + "/" + r["path"]} for r in result["archives"]]
    files.append({"filename": "reference.json", "sha256": sha(source), "bytes": source.stat().st_size,
                  "remote": result["reference_directory"] + "/reference.json"})
    estimate = (sum(r["bytes"] for r in files) + (2 << 20)) / 2**30 * rate
    assert estimate <= .2 and gross + .2 + 2 <= 25
    volume = _Volume.from_name("mvi-research-results")
    await volume.hydrate()
    for row in files:
        response = await volume.client._stub.VolumeGetFile2(api_pb2.VolumeGetFile2Request(volume_id=volume.object_id, path=row["remote"], client_pads_blocks=True))
        assert response.len == row["bytes"] and response.start == 0
        row["blocks"] = [{"url": url, "bytes": length} for url, length in zip(response.get_urls, _expected_block_lengths(response.start, response.len, len(response.get_urls)))]
    target = Path("artifacts/modal/round16-reference/scoped-blocks.json")
    target.write_text(json.dumps({"files": files, "estimated_egress_usd": estimate, "source_gross_usd": gross}), encoding="utf-8")
    print(json.dumps({"scoped_files": len(files), "bytes": sum(r["bytes"] for r in files), "estimated_egress_usd": estimate,
                      "scope": "Temporary read-only grants, no account credentials, URLs omitted"}))


if __name__ == "__main__":
    synchronize_api(main)()
