"""Close a root call that raised before persisting status; retain every slot."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import modal


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--app-id", required=True)
    args = parser.parse_args()
    assert Path(args.study).name == args.study
    root = Path("reports/studies/modal") / args.study
    launch = read(root / "launch.json")
    account = launch["payload"]["contract"]["account"]
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(account)
    call = modal.FunctionCall.from_id(launch["call_id"])
    graph = call.get_call_graph()

    def terminal(node):
        return node.status.name != "PENDING" and all(terminal(c) for c in node.children)

    assert graph and all(terminal(n) for n in graph), "Await live children before stopping the owned app"
    assert any(n.status.name != "SUCCESS" for n in graph), "Use the normal collector for a returned result"
    try:
        call.get(timeout=0)
    except Exception as exc:
        failure = {"status": "failed", "phase": "root_exception", "error_type": type(exc).__name__,
                   "error": re.sub(r"https?://\S+", "[URL omitted]", str(exc))[:800], "passed": False}
    else:
        raise ValueError("Root returned a value; use the normal final collector")
    info = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "info", args.app_id, "--json"], text=True))
    assert info["description"] == "mvi-" + args.study
    stopped = subprocess.run([sys.executable, "-m", "modal", "app", "stop", args.app_id], capture_output=True, text=True, check=False)
    output = stopped.stdout + stopped.stderr
    assert not stopped.returncode or "App is already stopped." in output
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    owned = [a for a in apps if a["app_id"] == args.app_id]
    assert not any(int(a["tasks"]) for a in owned)
    names = {**launch["payload"]["sources"], **launch.get("execution_sources", {})}
    checks = {n: hashlib.sha256((Path("scripts") / n).read_bytes()).hexdigest() == h for n, h in names.items()}
    assert all(checks.values())
    receipt = {"captured_at_utc": datetime.now(timezone.utc).isoformat(), "account": account,
               "root_call_id": launch["call_id"], "root_call": failure, "apps": owned, "source_checks": checks,
               "shutdown": {"app_id": args.app_id, "exit_code": stopped.returncode, "output": output.strip()},
               "billing": dataclasses.asdict(modal.Workspace.from_context().billing.summary()),
               "remote_status_file_preserved": read(root / "status.json"),
               "terminal_call_graph": [dataclasses.asdict(n) for n in graph]}
    (root / "final-billing-and-apps.json").write_text(json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8")
    ledger = [json.loads(s) for s in (Path("artifacts/modal") / args.study / "ledger.jsonl").read_text().splitlines()]
    attempts = [read(p) for p in (root / "attempts").glob("*.json")]
    attempt_actions = {p.stem for p in (root / "attempts").glob("*.json")}
    stages = {a["stage"] for a in attempts}
    unmatched = [r for r in ledger if "controller" not in r["action"] and r["action"] not in attempt_actions and r["action"] not in stages]
    budget = {"cap_usd": launch["payload"]["contract"]["budget_usd"], "held_reservations_usd": sum(r["reserved_usd"] for r in ledger),
              "attempts": attempts, "reservations_without_attempt_receipt": unmatched,
              "measured_active_usd": {s: sum(r["seconds"] * r["hourly_usd"] / 3600 for r in attempts if r["status"] == s) for s in ("completed", "failed")},
              "scope": "Every slot retained. Worker estimates exclude controller, startup, storage and egress."}
    assert budget["held_reservations_usd"] <= budget["cap_usd"]
    (root / "budget-ledger.json").write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"study": args.study, "root_exception": failure, "all_children_terminal": True, "retained_slots": len(ledger)}))


if __name__ == "__main__":
    main()
