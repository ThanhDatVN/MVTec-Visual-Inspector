"""Catalog recorded runs, frozen contracts and source symbols without running models.

Write private inventories outside Git with --archive-root. The public registry is
a lightweight index of already-versioned evidence; evidence types overlap and
must never be added together as a claimed number of independent experiments.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNKNOWN = "UNKNOWN_NOT_RECORDED"
FIELDS = ["experiment_id", "entity_type", "name", "objective", "problem", "hypothesis", "method", "dataset_split",
          "model_algorithm", "hyperparameters", "seed", "environment", "hardware", "metrics", "quantitative_result",
          "qualitative_result", "baseline", "strengths", "weaknesses", "failure_issue", "verified_cause", "inferred_cause",
          "lessons", "next_work", "execution_status", "quality_decision", "source_paths", "config_paths", "artifact_references", "evidence_status"]


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError):
        return None


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def relative(path):
    return path.relative_to(ROOT).as_posix()


def record(**values):
    return dict.fromkeys(FIELDS, UNKNOWN) | {key: compact(value) if isinstance(value, (dict, list, tuple)) else value for key, value in values.items()}


def save_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def decision(body):
    if not isinstance(body, dict):
        return UNKNOWN
    for key in ("pilot_winner", "seed0_winner"):
        if key in body:
            return "NO_ELIGIBLE_CANDIDATE" if body[key] is None else "PILOT_SELECTED_NOT_PRODUCTION_PROMOTION"
    if body.get("eligible_pilot") is False:
        return "CONDITIONAL_PILOT_NOT_OPENED"
    if body.get("official_checker_passed") and body.get("archive"):
        return "EXPORT_VALIDATED_NOT_A_PRIVATE_QUALITY_TEST"
    if body.get("passed") is False:
        return "RECORDED_CHECK_FAILED"
    if body.get("passed") is True:
        return "RECORDED_CHECKS_PASS_QUALITY_SCOPE_REQUIRES_SOURCE"
    return UNKNOWN


def catalog():
    rows = []
    with (ROOT / "reports/results_registry.csv").open(encoding="utf-8-sig", newline="") as stream:
        legacy = list(csv.DictReader(stream))
    for row in legacy:
        folder = ROOT / "reports/runs" / row["run_id"]
        spec = read(folder / "spec.json") or {}
        result = read(folder / "result.json") or {}
        metrics = {key: row[key] for key in ("image_auroc", "image_aupr", "aupro_005", "aupro_030", "segf1_3sigma", "fpr_at_op1", "recall_at_op1") if row.get(key)}
        rows.append(record(experiment_id="RUN-"+row["run_id"], entity_type="legacy_run", name=row["run_name"],
                           objective="Recorded resolved run; see its protocol/role before interpreting generalization",
                           method=row["method"], dataset_split={"dataset": row["dataset"], "category": row["category"], "split": row["split"], "role": row.get("notes")},
                           model_algorithm=spec.get("model", row["method"]), hyperparameters=spec,
                           seed=row["seed"], environment=result.get("provenance", {}).get("environment", UNKNOWN) if isinstance(result.get("provenance"), dict) else UNKNOWN,
                           hardware={key: row.get(key) for key in ("peak_vram_mb", "peak_rss_fit_mb", "peak_rss_predict_mb")},
                           metrics=list(metrics), quantitative_result=metrics, execution_status=row["status"],
                           quality_decision="NO_AGGREGATE_HYPOTHESIS_DECISION_FROM_ONE_CATEGORY_RUN",
                           source_paths=["reports/results_registry.csv", relative(folder / "spec.json"), relative(folder / "result.json")],
                           config_paths=[relative(folder / "spec.json")], artifact_references=[relative(folder)], evidence_status="VERIFIED_RECORDED_RUN"))
    config_files = sorted((ROOT / "configs/experiments/modal").glob("*"))
    for path in config_files:
        if not path.is_file():
            continue
        body = read(path)
        if body is None:
            import yaml
            try:
                body = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError, yaml.YAMLError):
                body = None
        if not isinstance(body, dict):
            continue
        rows.append(record(experiment_id="CONTRACT-"+path.stem, entity_type="modal_contract", name=body.get("stage", path.stem),
                           objective=body.get("stage", body.get("purpose", UNKNOWN)), problem=body.get("question", UNKNOWN),
                           hypothesis=body.get("hypothesis", UNKNOWN), method=body.get("method", body.get("arms", body.get("candidates", UNKNOWN))),
                           dataset_split={key: body[key] for key in ("categories", "split", "train", "normal_roles", "domain") if key in body},
                           model_algorithm=body.get("model", body.get("models", body.get("backbone", UNKNOWN))), hyperparameters=body,
                           seed=body.get("seed", body.get("seeds", body.get("deployment_seed", UNKNOWN))),
                           environment=body.get("compute", body.get("runtime", UNKNOWN)), hardware=body.get("gpu", body.get("hardware", UNKNOWN)),
                           metrics=body.get("primary_decision", body.get("quality_gates", UNKNOWN)),
                           execution_status="CONTRACT_ONLY_NOT_PROOF_OF_EXECUTION", quality_decision=UNKNOWN,
                           config_paths=[relative(path)], source_paths=[relative(path)], evidence_status="VERIFIED_RECORDED_CONTRACT"))
    for folder in sorted((ROOT / "reports/studies/modal").iterdir()):
        if not folder.is_dir():
            continue
        paths = [folder / name for name in ("launch.json", "result.json", "local-candidates.json", "candidates.json", "closeout.json", "final-billing-and-apps.json") if (folder / name).is_file()]
        if not paths:
            continue
        bodies = {path.name: read(path) for path in paths}
        launch = bodies.get("launch.json") or {}
        payload = launch.get("payload", {})
        contract = payload.get("contract", payload.get("cfg", {})) if isinstance(payload, dict) else {}
        contract = contract if isinstance(contract, dict) else {}
        result = bodies.get("result.json") or {}
        candidates = bodies.get("local-candidates.json") or bodies.get("candidates.json") or result
        match = re.match(r"round(\d+)(?:-|$)", folder.name)
        configs = [relative(path) for path in config_files if (match and re.match(r"round"+match[1]+r"(?:-|$)", path.stem)) or path.stem.startswith(folder.name)]
        source_names = list(payload.get("sources", {})) if isinstance(payload, dict) else []
        source_names = ["scripts/"+name for name in source_names]
        failures = [relative(path) for path in folder.glob("*fail*.json")]
        error_types = sorted(set(re.findall(r"\b[A-Z][A-Za-z]+(?:Error|Exception)\b", compact(bodies))))
        rows.append(record(experiment_id="STUDY-"+folder.name, entity_type="modal_study_receipts", name=contract.get("stage", folder.name),
                           objective=contract.get("stage", contract.get("purpose", UNKNOWN)), method=contract.get("arms", contract.get("method", UNKNOWN)),
                           dataset_split={key: contract[key] for key in ("categories", "split", "normal_roles", "domain") if key in contract},
                           model_algorithm=contract.get("model", contract.get("backbone", UNKNOWN)),
                           hyperparameters={"contract": contract, "config_references": configs}, seed=contract.get("seed", contract.get("seeds", UNKNOWN)),
                           environment={"account": contract.get("account", payload.get("account") if isinstance(payload, dict) else None), "remote_directory": launch.get("remote_directory")},
                           hardware=contract.get("gpu", contract.get("hardware", UNKNOWN)),
                           metrics=contract.get("primary_decision", UNKNOWN), quantitative_result={key: result[key] for key in ("macro", "images", "files", "passed") if key in result},
                           failure_issue={"recorded_error_types": error_types, "failed_receipt_paths": failures},
                           execution_status="HAS_LAUNCH_RECEIPT" if launch else "LOCAL_OR_COLLECTED_RECEIPTS_ONLY",
                           quality_decision=decision(candidates), source_paths=[relative(path) for path in paths]+source_names,
                           config_paths=configs, artifact_references={"directory": launch.get("remote_directory"), "archive": result.get("archive")},
                           evidence_status="VERIFIED_RECEIPTS_NO_INVENTED_MISSING_FIELDS"))
    for line in (ROOT / "reports/README.md").read_text(encoding="utf-8-sig").splitlines():
        if not line.startswith("| "):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 5 or cells[0] in {"id", "---"}:
            continue
        links = re.findall(r"\]\(([^)]+)\)", cells[4])
        rows.append(record(experiment_id="REPORT-"+re.sub(r"[^A-Za-z0-9]+", "-", cells[0]).strip("-"), entity_type="documented_report_summary",
                           name=cells[0], objective=cells[1], dataset_split=cells[2], quantitative_result=cells[3],
                           qualitative_result="Human-authored synthesis; inspect report to distinguish inference and measured evidence",
                           source_paths=["reports/"+link for link in links], execution_status="REPORT_SUMMARY_NOT_AN_ADDITIONAL_INDEPENDENT_RUN",
                           evidence_status="VERIFIED_EXISTING_REPORT_SUMMARY"))
    return rows


def source_map():
    rows = []
    for path in sorted((ROOT / "src/inspector").rglob("*.py")):
        text = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(text)
        module_doc = ast.get_docstring(tree) or ""
        rows.append({"path": relative(path), "symbol_type": "module", "symbol": path.stem, "line": 1, "signature": "", "purpose": module_doc.split("\n\n")[0]})
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            signature = ast.unparse(node.args) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else ", ".join(ast.unparse(base) for base in node.bases)
            doc = ast.get_docstring(node) or ""
            rows.append({"path": relative(path), "symbol_type": type(node).__name__, "symbol": node.name, "line": node.lineno, "signature": signature, "purpose": doc.split("\n\n")[0] or "Implementation helper; inspect surrounding caller and tests"})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    args = parser.parse_args()
    archive = args.archive_root.resolve()
    assert not archive.is_relative_to(ROOT), "Private inventories must remain outside Git"
    rows = catalog()
    public = ROOT / "reports/studies/project-audit-20261208"
    save_csv(public / "EXPERIMENT_REGISTRY.csv", rows, FIELDS)
    save_csv(archive / "MANIFEST/EXPERIMENT_INVENTORY.csv", rows, FIELDS)
    save_csv(archive / "MANIFEST/EXPERIMENT_REGISTRY.csv", rows, FIELDS)
    symbols = source_map()
    save_csv(public / "CODE_MAP.csv", symbols, list(symbols[0]))
    counts = Counter(row["entity_type"] for row in rows)
    summary = {"registry_rows": len(rows), "entity_counts": dict(counts), "source_symbol_rows": len(symbols),
               "counting_warning": "Evidence entities overlap; these counts are not additive independent experiments", "models_executed": 0, "paid_compute_started": 0}
    public.mkdir(parents=True, exist_ok=True)
    (public / "catalog-summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
