import io
import tarfile

import pytest
from modal_export_context import allowed, restore

from inspector.utils.hashing import hash_bytes


def test_export_context_preserves_exact_metadata_bytes_and_blocks_source_overwrite(tmp_path):
    body = b'{"windows_bytes": true}\r\n'
    name = "reports/studies/modal/sample/result.json"
    archive = tmp_path / "context.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo(name)
        member.size = len(body)
        tar.addfile(member, io.BytesIO(body))
    row = {"path": name, "bytes": len(body), "sha256": hash_bytes(body)}
    assert restore(archive, tmp_path / "root", [row]) == 1
    assert (tmp_path / "root" / name).read_bytes() == body
    assert not allowed("scripts/server_selected_recipe.py")
    with pytest.raises(ValueError):
        allowed("../reports/studies/modal/result.json")
