"""Close terminal calls including observed SDK TIMEOUT children; retain missing exposure."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import modal

from inspector.utils.hashing import hash_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, choices=("round66-matched-native", "round67-ungated-chunks", "round68-matched-recovery", "round69-ungated-recovery"))
    parser.add_argument("--app-id", required=True)
    args = parser.parse_args()
    folder = Path("reports/studies/modal") / args.study
    launch = json.loads((folder / "launch.json").read_text())
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(launch["payload"]["contract"]["account"])
    call = modal.FunctionCall.from_id(launch["call_id"])
    try:
        actual = call.get(timeout=0)
    except TimeoutError:
        raise RuntimeError("Root still pending; cannot close or recover") from None
    except Exception as exc:
        root = {"status": "failed", "sdk_raised": {"type": type(exc).__name__, "message": str(exc)[:1000]}}
    else:
        assert isinstance(actual, dict) and actual["status"] in ("completed", "failed")
        root = actual
    counts = Counter()

    def terminal(node):
        counts[node.status.name] += 1
        return node.status.name in ("SUCCESS", "FAILURE", "TIMEOUT", "TERMINATED", "CANCELLED") and all(terminal(c) for c in node.children)

    graph = call.get_call_graph()
    assert graph and all(terminal(node) for node in graph)
    checks = {n: hash_file(Path("scripts") / n) == digest for n, digest in launch["payload"]["sources"].items()}
    assert all(checks.values())
    stopped = subprocess.run([sys.executable, "-m", "modal", "app", "stop", args.app_id], capture_output=True, text=True)
    output = stopped.stdout + stopped.stderr
    assert stopped.returncode == 0 or "App is already stopped." in output
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    owned = [a for a in apps if a["app_id"] == args.app_id]
    assert not any(int(a["tasks"]) for a in owned)
    receipt = {"account": launch["payload"]["contract"]["account"], "captured_at_utc": datetime.now(timezone.utc).isoformat(),
               "root_call_id": launch["call_id"], "root_call": root, "call_status_counts": dict(counts),
               "source_checks": checks, "apps": owned, "shutdown": {"app_id": args.app_id, "exit_code": stopped.returncode, "output": output.strip()},
               "billing": dataclasses.asdict(modal.Workspace.from_context().billing.summary())}
    (folder / "final-billing-and-apps.json").write_bytes((json.dumps(receipt, indent=2, default=str) + "\n").encode())
    ledger_path = Path("artifacts/modal") / args.study / "ledger.jsonl"
    ledger = [json.loads(s) for s in ledger_path.read_text().splitlines()]
    attempts = [json.loads(p.read_text()) for p in (folder / "attempts").glob("*.json")]
    stages = {a["stage"] for a in attempts}
    budget = {"cap_usd": launch["payload"]["contract"]["budget_usd"], "held_reservations_usd": sum(r["reserved_usd"] for r in ledger),
              "attempts": attempts, "reservations_without_attempt_receipt": [r for r in ledger if r["action"] not in stages and "controller" not in r["action"]],
              "measured_active_usd": {s: sum(r["seconds"]*r["hourly_usd"]/3600 for r in attempts if r["status"] == s) for s in ("completed", "failed")},
              "scope": "Missing started exposure retained in full; terminal failures/timeouts are not silently replayed"}
    (folder / "budget-ledger.json").write_bytes((json.dumps(budget, indent=2) + "\n").encode())
    print(json.dumps({"study": args.study, "root": receipt["root_call"], "held_usd": budget["held_reservations_usd"], "active_tasks": 0}))


if __name__ == "__main__":
    main()
