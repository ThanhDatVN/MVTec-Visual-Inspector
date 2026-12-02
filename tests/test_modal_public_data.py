"""Cloud data transport must preserve the locked contents and public-only scope."""

import hashlib
import importlib.util
import io
import tarfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    'modal_public_data', Path(__file__).resolve().parents[1] / 'scripts/modal_public_data.py')
assert SPEC is not None and SPEC.loader is not None
transport = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(transport)


def archive_bytes(files):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode='w:gz') as archive:
        for name, value in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(value)
            archive.addfile(member, io.BytesIO(value))
    output.seek(0)
    return output


def test_stream_writes_only_locked_public_members_and_can_resume(tmp_path):
    name, data = 'can/train/good/000.png', b'locked image bytes'
    wanted = {name: hashlib.sha256(data).hexdigest()}
    files = {'can/test_private/000.png': b'excluded',
             'can/test_public/unlisted.png': b'excluded', name: data}
    assert transport.extract_public(archive_bytes(files), tmp_path, wanted) == 1
    assert (tmp_path / name).read_bytes() == data
    assert not (tmp_path / 'can/test_private').exists()
    assert not (tmp_path / 'can/test_public').exists()
    assert transport.extract_public(io.BytesIO(b'no second download'), tmp_path, wanted) == 0


def test_corrupt_member_never_becomes_a_completed_image(tmp_path):
    name = 'can/train/good/000.png'
    with pytest.raises(ValueError, match='checksum'):
        transport.extract_public(archive_bytes({name: b'wrong bytes'}), tmp_path,
                                 {name: hashlib.sha256(b'expected').hexdigest()})
    assert not (tmp_path / name).exists()


def test_private_manifest_is_rejected_before_download():
    with pytest.raises(ValueError, match='non-public'):
        transport.public_files({'category': 'can', 'entries': [{'split': 'test_private'}]})


def test_parallel_ranges_form_the_exact_ordered_archive_stream(tmp_path):
    name, data = 'can/train/good/000.png', b'locked image bytes'
    compressed = archive_bytes({'can/test_private/000.png': b'excluded', name: data}).getvalue()

    def opener(request, timeout):
        start, end = map(int, request.get_header('Range').removeprefix('bytes=').split('-'))
        response = io.BytesIO(compressed[start:end + 1])
        response.status = 206
        response.headers = {'Content-Range': f'bytes {start}-{end}/{len(compressed)}'}
        return response

    with transport.RangeReader('https://fixture.invalid', parallel=2, chunk_bytes=16, opener=opener) as stream:
        assert transport.extract_public(stream, tmp_path, {name: hashlib.sha256(data).hexdigest()}) == 1
    assert (tmp_path / name).read_bytes() == data
    assert not (tmp_path / 'can/test_private').exists()
