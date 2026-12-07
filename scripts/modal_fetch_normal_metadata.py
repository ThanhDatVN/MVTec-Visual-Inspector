"""Fetch only bounded known normal/fit JSON, never prediction files or model binaries."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import modal
from modal.exception import NotFoundError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, choices=("round66-matched-native", "round68-matched-recovery"))
    args = parser.parse_args()
    folder = Path("reports/studies/modal") / args.study
    launch = json.loads((folder / "launch.json").read_text())
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(launch["payload"]["contract"]["account"])
    volume = modal.Volume.from_name("mvi-research-results")
    observed = {}
    for cat in launch["payload"]["contract"]["categories"]:
        for name in ("fit.json", "normal.json"):
            relative = cat + "/" + name
            try:
                raw = b"".join(volume.read_file(launch["remote_directory"] + "/" + relative))
            except (NotFoundError, FileNotFoundError):
                observed[relative] = "missing"
                continue
            assert len(raw) <= 2 << 20
            doc = json.loads(raw)
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            observed[relative] = {"bytes": len(raw), "passed": doc.get("passed"), "seconds": doc.get("seconds")}
    print(json.dumps(observed))


if __name__ == "__main__":
    main()
