"""Compare frozen hybrid thresholds under the predefined loss on cached validation predictions."""

from __future__ import annotations

import argparse
from dataclasses import fields
import json
from math import isclose
from pathlib import Path

import yaml

from src.data.prepare import ROOT, read_csv, sha256
from src.evaluation.metrics import evaluate_system, expected_cost
from src.evaluation.run import ranked_higher, write_json, write_table
from src.hybrid import HybridTriage
from src.schemas.result import Decision, TriageResult


VERIFIED_METRICS = (
    "category_macro_f1",
    "critical_recall",
    "critical_without_escalation_count",
    "llm_call_count",
    "llm_call_rate",
    "escalation_count",
    "abstention_count",
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def restore_decision(row, taxonomy):
    result = TriageResult.model_validate(
        {name: row[name] for name in TriageResult.model_fields},
        context={"taxonomy": taxonomy},
    )
    metadata = {item.name: row[item.name] for item in fields(Decision) if item.name != "result"}
    return Decision(result, **metadata)


def cache_only(_text):
    raise RuntimeError("This study must only use precomputed validation decisions")


def replay(root, results):
    if not (results / "test_runs.json").is_file():
        raise ValueError("Complete the primary evaluation before replaying the optional validation study")

    selection_path = results / "validation_selection.json"
    predictions_path = results / "validation_predictions.json"
    grid_path = results / "threshold_validation.csv"
    selection = load_json(selection_path)
    freeze = load_json(results / "test_freeze.json")
    if selection["source"] != "validation" or freeze["selection"] != selection:
        raise ValueError("The validation selection differs from the frozen primary experiment")

    for relative, fingerprint in selection["fingerprint"]["assets"].items():
        if sha256(root / relative) != fingerprint:
            raise ValueError(f"The frozen source or configuration changed: {relative}")

    data = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))
    experiment = yaml.safe_load((root / "configs/experiment.yaml").read_text(encoding="utf-8"))
    taxonomy = data["taxonomy"]
    evaluation = experiment["evaluation"]
    hybrid_config = experiment["hybrid"]
    cost_config = experiment["cost_extension"]
    if cost_config["tune_on"] != "validation":
        raise ValueError("The cost sweep requires the frozen validation objective")
    validation_path = root / data["paths"]["processed_validation"]
    if sha256(validation_path) != selection["validation_sha256"]:
        raise ValueError("Validation data differ from the primary threshold study")

    gold = read_csv(validation_path)
    ids = [row["ticket_id"] for row in gold]
    cached_predictions = load_json(predictions_path)
    branches = {}
    for name in ("rules", "small_llm"):
        cached = cached_predictions[name]
        if [row["ticket_id"] for row in cached] != ids:
            raise ValueError(f"Validation IDs or row order differ in the {name} cache")
        branches[name] = [restore_decision(row, taxonomy) for row in cached]

    frozen_grid = {
        float(row["threshold"]) if row["threshold"] else None: row
        for row in read_csv(grid_path)
    }
    thresholds = list(hybrid_config["threshold_grid"])
    if hybrid_config["include_no_rule_bypass_diagnostic"]:
        thresholds.append(None)
    if set(thresholds) != frozen_grid.keys() or not len(ids) == len(set(ids)):
        raise ValueError("The cached validation grid or ID coverage changed")

    scores = []
    for threshold in thresholds:
        router = HybridTriage(taxonomy, cache_only, cache_only, threshold)
        predictions = [
            {"ticket_id": ticket_id, **router.combine(rule, llm if router.needs_llm(rule) else None).as_record()}
            for ticket_id, rule, llm in zip(ids, branches["rules"], branches["small_llm"], strict=True)
        ]
        report = evaluate_system(gold, predictions, taxonomy, evaluation)
        measured = {"category_macro_f1": report["tasks"]["category"]["macro_f1"], **report["operations"]}
        values = {name: measured[name] for name in VERIFIED_METRICS}
        for name, actual in values.items():
            if not isclose(actual, float(frozen_grid[threshold][name]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Replay changed {name} at threshold {threshold}")
        scores.append({
            "threshold": threshold,
            "expected_cost": expected_cost(gold, predictions, evaluation, cost_config),
            **values,
        })

    ranked_by_cost = [{"metric": "expected_cost", "order": "min"}, *hybrid_config["ranking"]]
    candidates = [score for score in scores if score["threshold"] is not None]
    chosen = candidates[0]
    for score in candidates[1:]:
        if ranked_higher(score, chosen, ranked_by_cost, hybrid_config["tolerance"]):
            chosen = score
    baseline = next(score for score in candidates if score["threshold"] == selection["threshold"])
    for score in scores:
        score["cost_selected"] = score is chosen
        score["primary_selected"] = score is baseline

    output = results / "cost_extension"
    sweep_path = output / "validation_cost_sweep.csv"
    write_table(sweep_path, scores)
    summary = {
        "scope": "validation_only",
        "study": "post_primary_cost_replay",
        "validation_rows": len(ids),
        "primary_validation_run_id": selection["run_id"],
        "execution_mode": selection["fingerprint"]["execution_mode"],
        "validation_data_sha256": selection["validation_sha256"],
        "validation_cache_sha256": sha256(predictions_path),
        "primary_threshold_grid_sha256": sha256(grid_path),
        "verified_metrics_at_each_threshold": list(VERIFIED_METRICS),
        "cost_weights": {key: value for key, value in cost_config.items() if key not in {"enabled", "tune_on"}},
        "primary": baseline,
        "cost_selected": chosen,
        "cost_difference": chosen["expected_cost"] - baseline["expected_cost"],
        "cost_sweep_sha256": sha256(sweep_path),
    }
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--results", type=Path, default=ROOT / "experiments/local_cpu_int8/results")
    args = parser.parse_args()
    summary = replay(args.root.resolve(), args.results.resolve())
    primary, selected = summary["primary"], summary["cost_selected"]
    print(f"Primary threshold {primary['threshold']:.2f}: cost {primary['expected_cost']:.6f}")
    print(f"Minimum-loss threshold {selected['threshold']:.2f}: cost {selected['expected_cost']:.6f}")
    print(args.results / "cost_extension")


if __name__ == "__main__":
    main()
