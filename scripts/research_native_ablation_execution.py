"""Execute frozen R66/R71 scoring with an asserted-lossless native storage adapter."""
from __future__ import annotations

import json

import research_native_ablation as frozen
import research_native_ablation_transferred as route
from research_native_float32 import exact_postprocess_map

from inspector.utils.hashing import hash_file


def evaluate_native(task):
    frozen.STUDY = route.DESTINATION
    frozen.postprocess_map = exact_postprocess_map
    return route.ORIGINAL_EVALUATE(task)


def main():
    route.evaluate_in_study = evaluate_native
    route.main()
    path = route.DESTINATION / "local-candidates.json"
    if path.exists():
        result = json.loads(path.read_text())
        result["evaluation_route"].update(execution_adapter_sha256=hash_file(__file__),
                                         native_storage_adapter_sha256=hash_file(route.DESTINATION.parents[3] / "scripts/research_native_float32.py"),
                                         every_native_storage_conversion_asserted_exact=True)
        path.write_bytes((json.dumps(result, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
