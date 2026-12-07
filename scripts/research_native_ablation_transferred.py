"""Route R71 arrays through the byte-frozen R66 evaluator and unchanged family gates."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import research_native_ablation as frozen

from inspector.utils.hashing import hash_file

ORIGINAL_EVALUATE = frozen.evaluate
DESTINATION = Path(__file__).resolve().parents[1] / "reports/studies/modal/round71-public-completion"


def evaluate_in_study(task):
    # Windows process workers import modules afresh; set their metadata path too.
    frozen.STUDY = DESTINATION
    return ORIGINAL_EVALUATE(task)


def main():
    root = Path(__file__).resolve().parents[1]
    studies = root / "reports/studies/modal"
    replay = json.loads((studies / "round66-matched-native/local-replay.json").read_text())
    assert replay["passed"] and replay["pinned"]["evaluator"] == hash_file(root / "scripts/research_native_ablation.py")
    assert replay["pinned"]["metric"] == hash_file(root / "scripts/research_paired_aupro.py")
    destination = studies / "round71-public-completion"
    destination.mkdir(parents=True, exist_ok=True)
    # The incumbent maps, evaluator bytes and family config are unchanged.
    # Preserve the already exact replay instead of inventing another quality gate.
    for relative in ("local-replay.json", "local-replay/sheet_metal.json", "local-replay/wallplugs.json"):
        target = destination / relative
        source = studies / "round66-matched-native" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert hash_file(target) == hash_file(source)
        else:
            shutil.copyfile(source, target)
    frozen.STUDY = destination
    frozen.evaluate = evaluate_in_study
    frozen.main()
    path = destination / "local-candidates.json"
    if path.exists():
        result = json.loads(path.read_text())
        result["evaluation_route"] = {"query_study": "round71-public-completion", "frozen_evaluator_sha256": hash_file(root / "scripts/research_native_ablation.py"),
                                      "metadata_router_sha256": hash_file(__file__), "family_gates_changed": False}
        path.write_bytes((json.dumps(result, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
