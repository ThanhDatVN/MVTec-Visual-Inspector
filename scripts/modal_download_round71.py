"""Download and verify the bounded public-only R71 array pack for local scoring."""
from __future__ import annotations

import hashlib
import json
import os
import tarfile
from pathlib import Path

import modal
from modal._utils.async_utils import synchronize_api
from modal.volume import _expected_block_lengths, _Volume
from modal_bundle_io import safe_relative
from modal_local_blocks import download
from modal_proto import api_pb2
from modal_round14_common import read
from modal_stage_audit import closed

from inspector.utils.hashing import hash_file


async def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    folder = Path("reports/studies/modal/round71-public-completion")
    stage, _ = closed("round71-public-completion")
    result, launch = stage["result"], read(folder / "launch.json")
    assert result["passed"] and result["images"] == 264 and not result["private_eligible"]
    cfg, archive = launch["payload"]["contract"], result["archive"]
    assert archive["bytes"] <= cfg["max_public_archive_bytes"]
    workspace = modal.Workspace.from_context()
    gross, rates = float((await workspace.billing.summary.aio()).metered_cost), await workspace.billing.rates.aio()
    expected_egress = 3 * archive["bytes"] / 2**30 * float(rates["egress_gib_cost"])
    assert expected_egress <= cfg["egress_hold_usd"]
    assert gross + sum(cfg[k] for k in ("egress_hold_usd", "retained_failed_envelope_usd", "future_other_hold_usd", "overhead_reserve_usd")) <= 30
    target = Path("artifacts/modal/round71-public")
    target.mkdir(parents=True, exist_ok=True)
    volume = _Volume.from_name("mvi-research-results")
    await volume.hydrate()
    response = await volume.client._stub.VolumeGetFile2(api_pb2.VolumeGetFile2Request(
        volume_id=volume.object_id, path=launch["remote_directory"] + "/" + archive["path"], client_pads_blocks=True))
    assert response.start == 0 and response.len == archive["bytes"]
    public = {"filename": "public-maps.tar.gz", "bytes": archive["bytes"], "sha256": archive["sha256"]}
    grant = {**public, "blocks": [{"url": u, "bytes": n} for u, n in zip(response.get_urls,
             _expected_block_lengths(response.start, response.len, len(response.get_urls)))]}
    path = await download(public, grant, target)
    extracted = (target / "extracted").resolve()
    extracted.mkdir(exist_ok=True)
    with tarfile.open(path, "r:gz") as tar:
        members = tar.getmembers()
        names = [m.name for m in members]
        assert len(names) == len(set(names)) and all(m.isfile() for m in members)
        index_member = tar.getmember("index.json")
        assert index_member.size <= 2 << 20
        raw = tar.extractfile(index_member).read()
        assert hashlib.sha256(raw).hexdigest() == archive["index_sha256"]
        index = json.loads(raw)
        assert index["payload_identity"] == launch["payload"]["identity"] and index["images"] == 264
        assert set(index["arms"]) == set(cfg["arms"]) and index["model_metadata"] == result["model_metadata"]
        expected = {"index.json": archive["index_sha256"]}
        for cat, rows in index["categories"].items():
            assert cat in cfg["categories"]
            for row in rows:
                relative = safe_relative(row["path"])
                assert relative.parts[:2] == (cat, "test_public") and relative.suffix == ".npz" and row["path"] not in expected
                expected[row["path"]] = row["sha256"]
        assert set(names) == set(expected) and len(names) == 265
        for member in members:
            safe_relative(member.name)
            assert member.size <= 32 << 20
            destination = extracted / member.name
            assert destination.resolve().is_relative_to(extracted) and not destination.is_symlink()
            raw = tar.extractfile(member).read()
            assert len(raw) == member.size and hashlib.sha256(raw).hexdigest() == expected[member.name]
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
    assert hash_file(path) == archive["sha256"]
    receipt = {"passed": True, "archive_sha256": archive["sha256"], "archive_bytes": archive["bytes"],
               "index_sha256": archive["index_sha256"], "members_verified": 265, "public_originals": 264,
               "extracted": str(extracted), "private_images_opened": 0, "public_quality_evaluated": False}
    (folder / "local-pack-readback.json").write_bytes((json.dumps(receipt, indent=2) + "\n").encode())
    print(json.dumps(receipt))


if __name__ == "__main__":
    synchronize_api(main)()
