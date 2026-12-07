"""Read terminal render-call exceptions without accessing private prediction values."""
from __future__ import annotations

import json
import os
import traceback
from pathlib import Path

import modal


def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "5"
    folder = Path("reports/studies/modal/round69-ungated-recovery")
    calls = json.loads((folder / "calls.json").read_text())
    call = modal.FunctionCall.from_id(calls["render-3072-3584"])
    try:
        value = call.get(timeout=0)
        observed = {"returned": value}
    except Exception as exc:
        observed = {"exception": type(exc).__name__, "message": str(exc)[:2000], "traceback": traceback.format_exc()[-10000:]}

    def node(n):
        return {"call_id": n.function_call_id, "status": n.status.name, "children": [node(c) for c in n.children]}

    observed["graph"] = [node(n) for n in call.get_call_graph()]
    (folder / "failed-page-sdk.json").write_bytes((json.dumps(observed, indent=2) + "\n").encode())
    print(json.dumps(observed))


if __name__ == "__main__":
    main()
