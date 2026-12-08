"""Cold CPU workers must install the pinned TIFF dependency before renderer imports."""
import builtins
from types import SimpleNamespace

import pytest

pytest.importorskip("modal")
import modal_round69_ungated_recovery as worker


def test_render_page_prepares_dependencies_before_import(monkeypatch, tmp_path):
    prepared = []
    monkeypatch.setattr(worker, "prepare", lambda _p: prepared.append(True) or {})
    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "server_render_ungated_chunks":
            assert prepared, "renderer imported in a cold environment"
            return SimpleNamespace(render=lambda *_args, **_kwargs: {"passed": True})
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    payload = {"failed_parent_directory": "/failed", "contract": {"submission_name": "trial"}}
    assert worker.render_page([0, 1], payload, tmp_path)["passed"]


def test_finalizer_prepares_dependencies_before_import(monkeypatch, tmp_path):
    class ReachedImportError(Exception):
        pass

    prepared = []
    monkeypatch.setattr(worker, "prepare", lambda _p: prepared.append(True) or {})
    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "server_finalize_bundle":
            assert prepared, "finalizer imported in a cold environment"
            raise ReachedImportError
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    with pytest.raises(ReachedImportError):
        worker.finalize({}, tmp_path, "identity")
