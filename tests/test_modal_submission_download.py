import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("modal")
from modal_download_submission import read_metadata


class AsyncOnlyReader:
    def __call__(self, _path):
        raise AssertionError("A blocking Modal iterator would deadlock inside the SDK synchronizer loop")

    async def aio(self, path):
        assert path == "/registered/receipt.json"
        for chunk in (b'{"passed":', b'true}'):
            yield chunk


def test_metadata_download_uses_async_volume_iterator():
    volume = SimpleNamespace(read_file=AsyncOnlyReader())
    assert asyncio.run(read_metadata(volume, "/registered/receipt.json")) == b'{"passed":true}'


def test_metadata_download_rejects_an_oversized_receipt():
    volume = SimpleNamespace(read_file=AsyncOnlyReader())
    with pytest.raises(ValueError, match="byte bound"):
        asyncio.run(read_metadata(volume, "/registered/receipt.json", maximum_bytes=4))
