"""Freeze all-public proxy classic budgets from its completed three-original normal profile."""
import json
import math
from pathlib import Path

from modal_round14_common import sha


def main():
    folder = Path("reports/studies/modal/round47-proxy-normal")
    result = json.loads((folder / "result.json").read_text())
    launch = json.loads((folder / "launch.json").read_text())
    assert result["passed"] and result["images"] == 24
    cats = launch["payload"]["contract"]["categories"]
    seconds, measurements = {}, {}
    for c in cats:
        doc = json.loads((folder / c / "query.json").read_text())
        assert doc["passed"] and doc["warm_repeat_bit_equal"]
        assert all(r["delivery_equivalence_passed"] for r in doc["checks"])
        index = json.loads((Path("reports/studies/modal/round22-fitted-pack/staging/classic") / c / "index.json").read_text())
        count = len(index["records"]["test_public"])
        bound = 1.5 * (doc["load_seconds"] + doc["query_seconds"][0] + max(doc["query_seconds"][1:3]) * count) + 60
        seconds[c] = 30 * math.ceil(bound / 30)
        measurements[c] = {"normal_query_metadata_sha256": sha(folder / c / "query.json"), "images": count}
    controller = sum(seconds.values()) + 600
    rates = launch["rates"]
    planned = (sum(s + 30 for s in seconds.values()) * rates["gpu"] + (controller + 30) * rates["controller"]) / 3600
    cfg = {"stage": "All-public frozen combined proxy classic after all24 normal delivery-equivalence checks", "account": 2,
           "phase": "test_public", "categories": cats, "seconds": seconds, "controller_seconds": controller,
           "measurements": measurements, "budget_usd": math.ceil(planned * 100) / 100,
           "maximum_relative_rms": 1e-5, "native_float16_maximum_ulp": 1, "strong_mask_pixel_equal": True,
           "combined_native_f16_quality_max_absolute_error": .003, "private_execution_eligible": False, "retries": 0}
    path = Path("configs/experiments/modal/round48-proxy-public-v1.json")
    assert not path.exists()
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"budget_usd": cfg["budget_usd"], "seconds": seconds}))


if __name__ == "__main__":
    main()
