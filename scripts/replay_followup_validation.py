"""Recombine archived T4 validation outputs under the predeclared follow-up policies."""

import argparse
import csv
import json
from dataclasses import fields
from math import isclose
from pathlib import Path

import yaml

from src.data.prepare import ROOT, read_csv, sha256
from src.evaluation.followup import validation_grid
from src.evaluation.metrics import evaluate_system
from src.hybrid import HybridTriage
from src.schemas.result import Decision, TriageResult


MEASURES = (
    "policy", "threshold", "category_macro_f1", "critical_count", "critical_detected_count",
    "critical_recall", "critical_without_escalation_count", "noncritical_escalation_count",
    "escalation_count", "llm_call_count", "rule_coverage_count", "rule_coverage",
    "rule_escalations_lost", "critical_rule_escalations_lost", "expected_cost", "selected",
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def restore_decision(row, taxonomy):
    result = TriageResult.model_validate(
        {name: row[name] for name in TriageResult.model_fields}, context={"taxonomy": taxonomy},
    )
    arguments = {field.name: row[field.name] for field in fields(Decision) if field.name != "result"}
    return Decision(result, **arguments)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def historical_split_comparison(root, archived, validation, validation_predictions, taxonomy, evaluation):
    test = read_csv(root / "data/processed/test.csv")
    test_manifest = load_json(root / "data/eval/manifest.json")
    if sha256(root / "data/processed/test.csv") != test_manifest["file_sha256"]["data/processed/test.csv"]:
        raise ValueError("The historical test differs from its manifest")
    reports = []
    for split, gold, predictions in (
        ("validation", validation, validation_predictions),
        ("test", test, load_json(archived / "predictions/hybrid.json")),
    ):
        for language in ("all", "ru", "en"):
            subset = [row for row in gold if language == "all" or row["language"] == language]
            ids = {row["ticket_id"] for row in subset}
            actual = [row for row in predictions if row["ticket_id"] in ids]
            operations = evaluate_system(subset, actual, taxonomy, evaluation)["operations"]
            report = {"split": split, "language": language, "tickets": len(subset)}
            report["families"] = len({row["scenario_family_id"] for row in subset})
            for name in ("critical_count", "critical_detected_count", "critical_recall",
                         "critical_without_escalation_count", "rule_coverage_count", "rule_coverage"):
                report[name] = operations[name]
            critical = {row["ticket_id"] for row in subset if row["priority"] == "critical"}
            report["rules_covered_critical"] = sum(row["rule_covered"] is True for row in actual
                                                   if row["ticket_id"] in critical)
            reports.append(report)
    return reports


def replay(root, archived, output):
    validation_path = root / "data/processed/validation.csv"
    selection = load_json(archived / "validation_selection.json")
    fingerprint = selection["fingerprint"]
    if (selection["source"] != "validation" or fingerprint["execution_mode"] != "cuda_nf4_fp16"
            or sha256(validation_path) != selection["validation_sha256"]
            or sha256(root / "data/processed/train.csv") != selection["train_sha256"]):
        raise ValueError("Cached predictions require the original T4 development data")
    for relative in ("configs/data.yaml", "configs/rules.yaml",
                     "configs/experiment.yaml", "src/rules/engine.py", "src/llm/classifier.py"):
        if sha256(root / relative) != fingerprint["assets"][relative]:
            raise ValueError(f"Cached branch outputs are incompatible with {relative}")
    model_path = "configs/models.yaml"
    logged, = (archived.parent / "mlruns").glob(f"*/{selection['run_id']}/artifacts/{model_path}")
    if (sha256(logged) != fingerprint["assets"][model_path]
            or yaml.safe_load(logged.read_text(encoding="utf-8"))["llm"]
            != yaml.safe_load((root / model_path).read_text(encoding="utf-8"))["llm"]):
        raise ValueError("The LLM inference settings differ from the archived validation run")
    config = yaml.safe_load((root / "configs/followup.yaml").read_text(encoding="utf-8"))
    experiment = yaml.safe_load((root / "configs/experiment.yaml").read_text(encoding="utf-8"))
    taxonomy = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))["taxonomy"]
    evaluation = experiment["evaluation"]
    validation = read_csv(validation_path)
    predictions_path = archived / "validation_predictions.json"
    cached = load_json(predictions_path)
    ids = [row["ticket_id"] for row in validation]
    branches = []
    for name in ("rules", "small_llm"):
        if [row["ticket_id"] for row in cached[name]] != ids:
            raise ValueError(f"Validation IDs differ in {name}")
        branches.append([restore_decision(row, taxonomy) for row in cached[name]])
    rules, llm = branches
    scores, _, sensitivity, choice = validation_grid(
        validation, rules, llm, taxonomy, evaluation, config, experiment["cost_extension"],
    )
    reference = {float(row["threshold"]): row for row in read_csv(archived / "threshold_validation.csv") if row["threshold"]}
    for row in scores:
        if row["policy"] == "legacy":
            for key in ("category_macro_f1", "critical_recall", "critical_without_escalation_count",
                        "escalation_count", "llm_call_count", "rule_coverage_count"):
                if not isclose(row[key], float(reference[row["threshold"]][key]), abs_tol=1e-12):
                    raise ValueError(f"Legacy replay mismatch in {key} at {row['threshold']}")
    router = HybridTriage(taxonomy, None, None, selection["threshold"])
    old_validation = [
        {"ticket_id": ticket, **router.combine(rule, model if router.needs_llm(rule) else None).as_record()}
        for ticket, rule, model in zip(ids, rules, llm, strict=True)
    ]
    historical = historical_split_comparison(root, archived, validation, old_validation, taxonomy, evaluation)

    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "threshold_validation.csv", [{key: row[key] for key in MEASURES} for row in scores])
    write_rows(output / "cost_sensitivity.csv", sensitivity)
    write_rows(output / "historical_split_comparison.csv", historical)
    summary = {
        "study": "followup_validation_replay", "source_validation_run_id": selection["run_id"],
        "source_validation_cache_sha256": sha256(predictions_path), "validation_sha256": sha256(validation_path),
        "execution_mode_of_cached_predictions": fingerprint["execution_mode"], "validation_rows": len(validation),
        "fresh_test_evaluated": False, "selection": {key: choice[key] for key in MEASURES},
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return choice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--archived", type=Path, default=ROOT / "experiments/cuda_nf4_fp16-c80fff21a5f5/results")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/followup_t4_validation_replay")
    args = parser.parse_args()
    choice = replay(args.root, args.archived, args.output)
    print(f"Archived validation replay: {choice['policy']} at {choice['threshold']:.2f}, cost {choice['expected_cost']:.6f}")


if __name__ == "__main__":
    main()
