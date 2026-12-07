"""Issue only SHA-listed owner bundle grants, omitted from logs and launch records."""
from __future__ import annotations

import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=("classic", "pca", "hm"), required=True)
    args = parser.parse_args()
    account = 4 if args.lane == "hm" else 1
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(account)
    study = "round23-head-pack" if account == 4 else "round22-fitted-pack"
    report, _ = closed(study)
    assert report["result"]["passed"] and not report["unresolved_started_reservations"]
    launch = read(Path("reports/studies/modal") / study / "launch.json")
    result = report["result"]
    archive = result["archive"] if account == 4 else next(r for r in result["archives"] if r["lane"] == args.lane)
    files = [{**{k: archive[k] for k in ("sha256", "bytes", "index_sha256")}, "filename": args.lane + ".tar",
              "remote": launch["remote_directory"] + "/" + archive["path"], "volume": "mvi-research-results", "lane": args.lane}]
    if account == 4:
        info = result["checkpoint"]
        files.append({"filename": info["resolved_blob_name"], "remote": info["checkpoint"].removeprefix("/cache"),
                      "volume": "mvi-research-cache", "sha256": info["sha256"], "bytes": info["bytes"], "lane": "checkpoint"})
    w = modal.Workspace.from_context()
    rates, billing = await w.billing.rates.aio(), await w.billing.summary.aio()
    gross = float(billing.metered_cost)
    estimate = (sum(r["bytes"] for r in files) + (2 << 20)) / 2**30 * float(rates["egress_gib_cost"])
    cap = 1.25 if account == 4 else .65
    # Source1's cap covers BOTH lanes, not each archive independently.
    source_total = sum(r["bytes"] for r in result["archives"]) if account == 1 else sum(r["bytes"] for r in files)
    assert (source_total + (4 << 20)) / 2**30 * float(rates["egress_gib_cost"]) <= cap
    assert gross + cap + 2 <= 30
    for row in files:
        volume = _Volume.from_name(row["volume"])
        await volume.hydrate()
        response = await volume.client._stub.VolumeGetFile2(api_pb2.VolumeGetFile2Request(
            volume_id=volume.object_id, path=row["remote"], client_pads_blocks=True))
        assert response.len == row["bytes"] and response.start == 0
        row["blocks"] = [{"url": url, "bytes": length} for url, length in zip(response.get_urls,
                         _expected_block_lengths(response.start, response.len, len(response.get_urls)))]
    path = Path("artifacts/modal/full-transfer") / (args.lane + "-grants.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"files": files, "estimated_egress_usd": estimate, "source_gross_usd": gross,
                               "source_cap_usd": cap, "source_account": account}), encoding="utf-8")
    print(json.dumps({"lane": args.lane, "files": len(files), "bytes": sum(r["bytes"] for r in files),
                      "estimated_egress_usd": estimate, "scoped_urls_recorded": False}))


if __name__ == "__main__":
    synchronize_api(main)()
