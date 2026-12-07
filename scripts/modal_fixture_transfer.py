"""Move the tiny raw-component diagnostic fixture between owner volumes via local artifacts."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import modal
from modal_round14_common import read, sha
from report_round11 import closed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("download", "upload"), required=True)
    args = parser.parse_args()
    root = Path("reports/studies/modal/round31-component-reference")
    stage, _ = closed(root.name)
    assert stage["result"]["passed"]
    row = stage["result"]["archive"]
    assert row["bytes"] < 32 << 20
    local = Path("artifacts/modal/full-transfer/component-fixtures.tar")
    volume = modal.Volume.from_name("mvi-research-results")
    target = "/round31-fixtures/" + row["sha256"][:20] + "/component-fixtures.tar"
    if args.action == "download":
        assert os.environ.get("MVI_MODAL_ACCOUNT") == "1"
        assert float(modal.Workspace.from_context().billing.summary().metered_cost) + .65 + .01 + 2 <= 30
        remote = read(root / "launch.json")["remote_directory"] + "/" + row["path"]
        local.parent.mkdir(parents=True, exist_ok=True)
        with local.open("wb") as stream:
            for block in volume.read_file(remote):
                stream.write(block)
    else:
        assert os.environ.get("MVI_MODAL_ACCOUNT") == "2"
        assert local.stat().st_size == row["bytes"] and sha(local) == row["sha256"]
        with volume.batch_upload() as batch:
            batch.put_file(local, target)
        receipt = {"source_study": root.name, "source_account": 1, "destination_account": 2,
                   "remote_path": target, **row, "private_rgb_opened": 0, "credentials_transferred": False}
        Path("reports/studies/modal/round31-fixture-transfer.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    assert local.stat().st_size == row["bytes"] and sha(local) == row["sha256"]
    print(json.dumps({"action": args.action, "bytes": row["bytes"], "sha256": row["sha256"], "remote_path": target}))


if __name__ == "__main__":
    main()
