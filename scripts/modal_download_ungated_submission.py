"""Download the officially checked submission and independently read back every archive member."""
from __future__ import annotations

import hashlib
import json
import os
import tarfile
from pathlib import Path

import modal
from modal._utils.async_utils import synchronize_api
from modal.volume import _expected_block_lengths, _Volume
from modal_envelope_budget import projected
from modal_local_blocks import download
from modal_proto import api_pb2
from modal_round14_common import read
from modal_stage_audit import closed
from server_verify_ungated_chunks_provenance import verify

from inspector.utils.hashing import hash_file


async def read_metadata(volume, path, *, maximum_bytes=8 << 20):
    body = bytearray()
    async for chunk in volume.read_file.aio(path):
        body.extend(chunk)
        if len(body) > maximum_bytes:
            raise ValueError("Metadata exceeds the registered byte bound")
    return bytes(body)


async def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "5"
    study = "round72-ungated-finish"
    stage, _ = closed(study)
    result = stage["result"]
    assert result["passed"] and result["official_checker_passed"] and result["archive_members_readback"]
    launch = read(Path("reports/studies/modal") / study / "launch.json")
    archive = result["archive"]
    workspace = modal.Workspace.from_context()
    gross, rates = float((await workspace.billing.summary.aio()).metered_cost), await workspace.billing.rates.aio()
    envelope = projected(5, gross)
    egress = launch["payload"]["contract"]["egress_hold_usd"]
    estimate = 3 * archive["bytes"] / 2**30 * float(rates["egress_gib_cost"])
    future = launch["payload"]["contract"]["future_research_hold_usd"]
    retained = launch["payload"]["contract"]["retained_failed_export_envelope_usd"]
    retained += launch["payload"]["contract"]["retained_closed_driver_hold_usd"]
    retained += launch["payload"]["contract"]["retained_r69_missing_started_usd"]
    assert estimate <= egress and envelope["compute_upper_bound_usd"] + egress + future + retained + 2 <= 30
    name = Path(archive["path"]).name
    assert name.endswith(".tar.gz")
    target = Path("artifacts/submissions") / name.removesuffix(".tar.gz")
    target.mkdir(parents=True, exist_ok=True)
    volume = modal.Volume.from_name("mvi-research-results")
    validation = result["validation"]
    raw = await read_metadata(volume, launch["remote_directory"] + "/" + validation["path"], maximum_bytes=validation["bytes"])
    assert len(raw) == validation["bytes"] and hashlib.sha256(raw).hexdigest() == validation["sha256"]
    (target / "validation.json").write_bytes(raw)
    report = json.loads(raw)
    assert report["archive_sha256"] == archive["sha256"] and report["images"] == 4090 and report["files"] == 8180
    provenance_raw = await read_metadata(volume, launch["remote_directory"] + "/render-provenance.json")
    assert len(provenance_raw) <= 8 << 20
    provenance = json.loads(provenance_raw)
    manifest = Path("artifacts/private-export/input-manifest.json")
    expected_manifest = next(row for row in launch["payload"]["context"]["files"] if row["path"] == manifest.as_posix())
    assert hash_file(manifest) == expected_manifest["sha256"]
    archives = {f: read(Path("reports/studies/modal") / f"round44-{f}-private-pack/result.json")["archive"] for f in ("base", "pca", "hm")}
    assert all(all(item[k] == launch["payload"]["input_archives"][field][k] for k in item) for field, item in archives.items())
    verification = verify(provenance, read(manifest)["records"], archives=archives,
                          quality_sha256=result["public_quality_sha256"], manifest_sha256=hash_file(manifest),
                          renderer_sha256=launch["payload"]["sources"]["server_render_ungated_chunks.py"],
                          legacy_renderer_sha256=launch["payload"]["sources"]["server_render_ungated.py"], members=report["sha256"])
    assert verification["images"] == 4090 and verification["files"] == 8180
    (target / "render-provenance.json").write_bytes(provenance_raw)
    internal = _Volume.from_name("mvi-research-results")
    await internal.hydrate()
    response = await internal.client._stub.VolumeGetFile2(api_pb2.VolumeGetFile2Request(
        volume_id=internal.object_id, path=launch["remote_directory"] + "/" + archive["path"], client_pads_blocks=True))
    assert response.len == archive["bytes"] and response.start == 0
    public = {"filename": name, "sha256": archive["sha256"], "bytes": archive["bytes"]}
    grant = {**public, "blocks": [{"url": url, "bytes": size} for url, size in zip(response.get_urls,
             _expected_block_lengths(response.start, response.len, len(response.get_urls)))]}
    path = await download(public, grant, target)
    expected = {name.removesuffix(".tar.gz") + "/" + rel: digest for rel, digest in report["sha256"].items()}
    with tarfile.open(path, "r:gz") as tar:
        members = tar.getmembers()
        assert len(members) == 8180 and {m.name for m in members} == set(expected) and all(m.isfile() for m in members)
        for member in members:
            digest = hashlib.sha256()
            with tar.extractfile(member) as source:
                while block := source.read(4 << 20):
                    digest.update(block)
            assert digest.hexdigest() == expected[member.name]
    assert hash_file(path) == archive["sha256"]
    checksums = [archive["sha256"] + "  " + name,
                 hashlib.sha256(raw).hexdigest() + "  validation.json",
                 hashlib.sha256(provenance_raw).hexdigest() + "  render-provenance.json"]
    (target / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    local = {"passed": True, "archive": str(path.resolve()), "archive_sha256": archive["sha256"], "archive_bytes": archive["bytes"],
             "images": 4090, "files": 8180, "local_archive_members_readback": True, "official_checker_passed": True,
             "render_provenance_verified": True, "render_provenance_sha256": hashlib.sha256(provenance_raw).hexdigest(),
             "private_quality_evaluated": False, "web_submitted": False}
    (target / "local-readback.json").write_text(json.dumps(local, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(local))


if __name__ == "__main__":
    synchronize_api(main)()
