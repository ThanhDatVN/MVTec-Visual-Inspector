"""Preemption must reuse submitted calls, preserve reservations and stop on ambiguity."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from modal_durable_control import DurableControl


def control(tmp_path, counter, clock):
    def reserve():
        counter["reservations"] += 1
        (tmp_path / "ledger.jsonl").write_text('{"reserved_usd":1}\n')

    return DurableControl(tmp_path, policy="frozen", seconds=1000, reserve=reserve, commit=lambda: None, verify=lambda: None, now=lambda: clock[0])


def test_reentry_waits_existing_calls_without_new_reservations_or_duplicates(tmp_path):
    counter, clock, spawned = {"reservations": 0}, [100.], []

    def spawn(item):
        spawned.append(item)
        return "call-" + item

    first = control(tmp_path, counter, clock)
    with pytest.raises(RuntimeError, match="InterruptedError"):
        first.run(["a", "b"], key=str, spawn=spawn, get=lambda *_: (_ for _ in ()).throw(InterruptedError()), worker_seconds=100)
    second = control(tmp_path, counter, clock)
    rows = second.run(["a", "b", "c"], key=str, spawn=spawn, get=lambda call, _: call, worker_seconds=100)
    assert counter["reservations"] == 1 and spawned == ["a", "b", "c"]
    assert rows == {"a": "call-a", "b": "call-b", "c": "call-c"}


def test_ambiguous_spawn_is_not_retried_after_reentry(tmp_path):
    counter, clock = {"reservations": 0}, [100.]
    first = control(tmp_path, counter, clock)
    with pytest.raises(ConnectionError):
        first.run(["a"], key=str, spawn=lambda _: (_ for _ in ()).throw(ConnectionError("uncertain RPC")), get=lambda *_: None, worker_seconds=100)
    second = control(tmp_path, counter, clock)
    with pytest.raises(RuntimeError, match="no automatic duplicate"):
        second.run(["a"], key=str, spawn=lambda _: pytest.fail("duplicate spawn"), get=lambda *_: None, worker_seconds=100)
    assert counter["reservations"] == 1


def test_reentry_cannot_reset_wall_clock_envelope(tmp_path):
    counter, clock = {"reservations": 0}, [100.]
    control(tmp_path, counter, clock)
    clock[0] = 1101.
    with pytest.raises(TimeoutError, match="expired"):
        control(tmp_path, counter, clock)
    assert counter["reservations"] == 1
