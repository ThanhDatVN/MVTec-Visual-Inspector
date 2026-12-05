"""Registered per-seed and new-seed-only pooled safeguards."""
from modal_pca_native_fusion_report import decision


def gates_for(rows, cfg):
    gates = {}
    for seed in cfg["design"]["seeds"]:
        for label, reference, rule in (("paired", f"mean_std_s{seed}", "decision"), ("balanced_mean", "pca_mean", "mean_decision")):
            pairs = {c: {"control": r["aupro_005"][reference], "candidate": r["aupro_005"][f"mean_hm_s{seed}"]} for c, r in rows.items()}
            gates[f"s{seed}_{label}"] = decision({"replay_passed": True, "categories": pairs}, {**cfg, "decision": cfg[rule]})
    pairs = {c: {kind: {s: sum(r["aupro_005"][f"mean_{method}_s{seed}"][s] for seed in (1, 2)) / 2 for s in ("all", "regular", "shift")}
                   for kind, method in (("control", "std"), ("candidate", "hm"))} for c, r in rows.items()}
    gates["new_seed_mean"] = decision({"replay_passed": True, "categories": pairs}, {**cfg, "decision": cfg["pooled_decision"]})
    return gates


