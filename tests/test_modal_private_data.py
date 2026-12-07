import hashlib
import io
import tarfile

import pytest
from modal_private_data import extract_registered


def archive():
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as tar:
        for name, value in (("can/ground_truth/secret.png", b"labels"), ("can/test_private/000.png", b"rgb")):
            member = tarfile.TarInfo(name)
            member.size = len(value)
            tar.addfile(member, io.BytesIO(value))
    stream.seek(0)
    return stream


def test_private_staging_writes_only_registered_rgb_and_checks_hash(tmp_path):
    row = {"id": "can/test_private/000.png", "bytes": 3, "input_sha256": hashlib.sha256(b"rgb").hexdigest()}
    assert extract_registered(archive(), tmp_path, [row]) == 1
    assert [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()] == [row["id"]]
    with pytest.raises(ValueError, match="checksum"):
        extract_registered(archive(), tmp_path, [{**row, "input_sha256": "0" * 64}])


@pytest.mark.parametrize("identity", ["../test_private/a.png", "/can/test_private/a.png", "can/ground_truth/a.png", "can\\test_private\\a.png"])
def test_private_staging_rejects_unsafe_or_label_paths(tmp_path, identity):
    with pytest.raises(ValueError):
        extract_registered(archive(), tmp_path, [{"id": identity, "bytes": 3, "input_sha256": "0" * 64}])
