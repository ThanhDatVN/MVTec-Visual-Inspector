"""Read-only investigation of a public archive checksum failure; no URLs or map values printed."""
import asyncio
import hashlib
import json
import os
from pathlib import Path

from modal._utils.http_utils import _http_client_with_tls
from modal.volume import _expected_block_lengths, _Volume
from modal_proto import api_pb2
from modal_round14_common import read


async def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "2"
    folder = Path("reports/studies/modal/round44-pca-public-pack")
    launch, result = read(folder / "launch.json"), read(folder / "result.json")
    row = result["archive"]
    volume = _Volume.from_name("mvi-research-results")
    await volume.hydrate()
    response = await volume.client._stub.VolumeGetFile2(api_pb2.VolumeGetFile2Request(
        volume_id=volume.object_id, path=launch["remote_directory"] + "/" + row["path"], client_pads_blocks=True))
    lengths = list(_expected_block_lengths(response.start, response.len, len(response.get_urls)))
    cache = Path("artifacts/modal/output-packs/round44-pca-public-pack") / ("blocks-" + row["sha256"][:24])
    async with _http_client_with_tls(timeout=120) as session:
        for i in (79, 80, 81, 116):
            async with session.get(response.get_urls[i]) as remote:
                assert remote.status == 200
                body = await remote.read()
            padded = body.ljust(lengths[i], b"\0")
            saved = (cache / (str(i) + "-" + str(lengths[i]) + ".block")).read_bytes()
            print(json.dumps({"block": i, "response_bytes": len(body), "expected_bytes": lengths[i], "cached_equal": padded == saved,
                              "fresh_sha256": hashlib.sha256(padded).hexdigest(),
                              "first_difference": next((j for j, (a, b) in enumerate(zip(padded, saved)) if a != b), None)}), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
