"""Resume controller waits within one wall-clock envelope; never repeat a spawn."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


class DurableControl:
    def __init__(self, directory, *, policy, seconds, reserve, commit, verify, now=time.time):
        self.folder, self.commit, self.now = Path(directory), commit, now
        verify()
        ledger, state = self.folder / "ledger.jsonl", self.folder / "controller-state.json"
        self.folder.mkdir(parents=True, exist_ok=True)
        if ledger.exists():
            if not state.exists():
                raise RuntimeError("Existing reservation without controller checkpoint; explicit recovery required")
            self.state = self.read(state)
            if self.state["policy"] != policy or self.state["seconds"] != seconds:
                raise ValueError("Controller policy changed")
            if hashlib.sha256(ledger.read_bytes()).hexdigest() != self.state["ledger_sha256"]:
                raise ValueError("Reservation ledger changed")
        else:
            reserve()
            started = now()
            self.state = {"policy": policy, "started": started, "deadline": started + seconds,
                          "seconds": seconds, "ledger_sha256": hashlib.sha256(ledger.read_bytes()).hexdigest()}
            self.write(state, self.state)
        self.calls = self.read(self.folder / "calls.json") if (self.folder / "calls.json").exists() else {}
        self.intents = self.read(self.folder / "spawn-intents.json") if (self.folder / "spawn-intents.json").exists() else {}
        self.persist()
        self.remaining()

    @staticmethod
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def write(path, value):
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    def persist(self):
        self.write(self.folder / "calls.json", self.calls)
        self.write(self.folder / "spawn-intents.json", self.intents)
        self.commit()

    def remaining(self):
        remaining = self.state["deadline"] - self.now()
        if remaining <= 0:
            raise TimeoutError("Original controller wall-clock envelope expired")
        return remaining

    def run(self, items, *, key, spawn, get, worker_seconds, width=2, after_batch=lambda: None):
        rows = {}
        for start in range(0, len(items), width):
            selected = items[start:start + width]
            for item in selected:
                name = key(item)
                if name in self.calls:
                    continue
                if name in self.intents:
                    raise RuntimeError("Spawn outcome unknown for " + name + "; no automatic duplicate")
                if self.remaining() < worker_seconds + 30:
                    raise TimeoutError("Insufficient original controller time to submit a new worker")
                self.intents[name] = {"policy": self.state["policy"], "at": self.now()}
                self.persist()  # Durable intent precedes the potentially ambiguous RPC.
                self.calls[name] = spawn(item)
                self.persist()
            errors = []
            for item in selected:
                try:
                    rows[key(item)] = get(self.calls[key(item)], self.remaining())
                except Exception as exc:
                    errors.append(key(item) + ":" + type(exc).__name__ + ":" + str(exc)[:700])
            after_batch()
            if errors:
                raise RuntimeError("; ".join(errors))
        return rows
