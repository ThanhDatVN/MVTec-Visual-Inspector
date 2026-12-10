"""A worker's terminal state must not depend on its pending parent or sibling."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("modal")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def node(call_id, status, children=()):
    return SimpleNamespace(function_call_id=call_id, status=SimpleNamespace(name=status), children=children)


def test_terminal_worker_can_be_recovered_while_parent_and_sibling_are_pending():
    terminal_target = importlib.import_module("modal_round72_ungated_finish").terminal_target
    graph = [node("controller", "PENDING", [node("failed-page", "FAILURE"), node("sibling", "PENDING")])]
    assert terminal_target(graph, "failed-page")
    assert not terminal_target(graph, "sibling")


def test_pending_descendant_unknown_or_ambiguous_target_cannot_be_recovered():
    terminal_target = importlib.import_module("modal_round72_ungated_finish").terminal_target
    graph = [node("parent", "SUCCESS", [node("worker", "FAILURE", [node("child", "PENDING")])])]
    assert not terminal_target(graph, "worker")
    assert not terminal_target(graph, "missing")
    assert not terminal_target([node("same", "FAILURE"), node("same", "FAILURE")], "same")


def test_timeout_is_terminal_only_for_the_matched_worker():
    terminal_target = importlib.import_module("modal_round72_ungated_finish").terminal_target
    assert terminal_target([node("root", "PENDING", [node("worker", "TIMEOUT")])], "worker")
