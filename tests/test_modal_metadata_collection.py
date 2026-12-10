from types import SimpleNamespace

import pytest

pytest.importorskip("modal")
from modal.exception import NotFoundError
from modal_collect_stage import metadata_names


def test_collector_reads_only_shallow_receipt_scopes():
    calls = []
    contents = {"/study": ["calls.json", "status.json", "cat"],
                "/study/attempts": ["cat-query.json"], "/study/started": ["cat-query.json"],
                "/study/cat": ["query.json", "image-checkpoints", "private-components", "masks"]}

    def listing(path, *, recursive):
        assert recursive is False
        calls.append(path)
        return [SimpleNamespace(path=path + "/" + name) for name in contents[path]]

    names = metadata_names("/study", ["cat"], listing)
    assert names == ["attempts/cat-query.json", "calls.json", "cat/query.json", "started/cat-query.json", "status.json"]
    assert set(calls) == set(contents)


def test_collector_allows_optional_receipt_directory_to_be_absent():
    def listing(path, *, recursive):
        if path != "/study":
            raise NotFoundError("not created")
        return [SimpleNamespace(path="study/result.json")]

    assert metadata_names("/study", [], listing) == ["result.json"]
