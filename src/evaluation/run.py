"""Run a technical check, tune on validation, or evaluate the sealed test corpus."""

from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
import platform
from pprint import pprint
from random import seed as set_seed
from time import perf_counter
from pathlib import Path

import numpy as np
import yaml

from src.baseline.classifiers import MajorityTriage, TfidfLogregTriage
from src.data.prepare import ROOT, read_csv, sha256
from src.evaluation.followup import assert_rule_escalations_preserved, validation_grid
from src.evaluation.metrics import evaluate_slices, evaluate_system, expected_cost, error_analysis
from src.evaluation.plots import save_evaluation_plots
from src.evaluation.statistics import paired_bootstrap
from src.hybrid import HybridTriage
from src.llm.classifier import SmallLLMTriage, TransformersGeneration
from src.rules import RuleTriage


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    return value


def json_text(value):
    return json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json_text(value), encoding="utf-8")
    temporary.replace(path)


def table_cell(value):
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(json_safe(value), ensure_ascii=False, allow_nan=False)
    return json_safe(value)


def write_table(path, rows):
    rows = list(rows)
    headers = dict.fromkeys(key for row in rows for key in row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(headers))
        if headers:
            writer.writeheader()
            writer.writerows({key: table_cell(value) for key, value in row.items()} for row in rows)


def finite_metrics(items):
    return {name: float(value) for name, value in items.items() if isinstance(value, (int, float)) and math.isfinite(value)}


def file_fingerprints(root, paths):
    return {str(path.relative_to(root)): sha256(path) for path in sorted(paths)}


def runtime_versions():
    names = (
        "numpy", "pandas", "scipy", "scikit-learn", "pydantic", "pyyaml", "pyarrow",
        "torch", "transformers", "tokenizers", "accelerate", "bitsandbytes", "mlflow", "matplotlib",
    )
    versions = {"python": platform.python_version()}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


class Experiment:
    def __init__(self, root, output, device, cpu_threads, protocol="original"):
        import torch

        self.root = root
        self.output = output
        self.results = output / "results"
        self.config = {name: yaml.safe_load((root / f"configs/{name}.yaml").read_text(encoding="utf-8"))
                       for name in ("data", "models", "rules", "experiment")}
        self.experiment = self.config["experiment"]
        self.evaluation = self.experiment["evaluation"]
        self.followup = None
        if protocol == "followup":
            from src.evaluation.environment import verify_followup_runtime

            self.followup = yaml.safe_load((root / "configs/followup.yaml").read_text(encoding="utf-8"))
            self.evaluation = {**self.evaluation, "slices": [{"name": "pooled"}]}
            runtime = verify_followup_runtime(torch, use_cuda=device == "cuda" or (device == "auto" and torch.cuda.is_available()))
        self.taxonomy = self.config["data"]["taxonomy"]
        self.seed = self.experiment["seed"]
        set_seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.set_num_threads(cpu_threads)

        start = perf_counter()
        self.backend = TransformersGeneration(self.config["models"]["llm"], self.taxonomy, device=device)
        self.model_load_s = perf_counter() - start
        self.training = read_csv(root / self.config["data"]["paths"]["processed_train"])
        self.validation = read_csv(root / self.config["data"]["paths"]["processed_validation"])
        models = self.config["models"]
        self.systems = {
            "majority": MajorityTriage(self.taxonomy, models["majority"]).fit(self.training),
            "tfidf_logreg": TfidfLogregTriage(self.taxonomy, models["tfidf_logreg"], self.seed).fit(self.training),
            "rules": RuleTriage(self.taxonomy, self.config["rules"]),
            "small_llm": SmallLLMTriage(self.taxonomy, models["llm"], self.backend),
        }
        self.versions = runtime_versions()
        self.model_config = models["llm"]
        self.fingerprint = {
            "assets": file_fingerprints(root, [*root.glob("configs/*.yaml"), *root.glob("src/**/*.py")]),
            "packages": self.versions,
            "execution_mode": self.backend.mode,
            "device": self.backend.device_details,
            "prompt_sha256": hashlib.sha256(self.model_config["system_prompt"].encode("utf-8")).hexdigest(),
            "model_revision": self.model_config["revision"],
            "seed": self.seed,
        }
        if self.followup is not None:
            self.fingerprint.update({"protocol": "followup", "runtime_verification": runtime})
        os.environ[self.experiment["tracking"]["allow_file_store_environment_variable"]] = "true"
        import mlflow

        self.mlflow = mlflow
        log_dir = output / self.experiment["tracking"]["directory_relative_to_drive_root"]
        mlflow.set_tracking_uri(log_dir.resolve().as_uri())
        mlflow.set_experiment(self.experiment["tracking"]["experiment_name"])

    def hybrid(self, threshold, *, preserve_rule_escalation=False):
        return HybridTriage(
            self.taxonomy, self.systems["rules"], self.systems["small_llm"], threshold,
            preserve_rule_escalation=preserve_rule_escalation,
        )

    def warmup_rows(self):
        count = self.experiment["latency"]["warmup_requests"]
        representatives = [next(row for row in self.validation if row["priority"] == priority)
                           for priority in self.taxonomy["priorities"]]
        remainder = [row for row in self.validation if row not in representatives]
        return (representatives + remainder)[:count]

    def decision_record(self, row, decision, elapsed):
        return {"ticket_id": row["ticket_id"], **decision.as_record(), "latency_s": elapsed}

    def predict(self, system, rows, warmup=()):
        for item in warmup:
            system(item["text"])
        result = []
        for index, row in enumerate(rows, start=1):
            self.backend.synchronize()
            start = perf_counter()
            decision = system(row["text"])
            self.backend.synchronize()
            result.append(self.decision_record(row, decision, perf_counter() - start))
            if index % 25 == 0 and len(rows) >= 100:
                print(f"Processed {index}/{len(rows)}", flush=True)
        return result

    def log(self, phase, system, report, data_hash, *, threshold=None, artifacts=()):
        with self.mlflow.start_run(run_name=f"{phase}:{system}") as run:
            self.mlflow.set_tags({"role": phase, "system": system, "mode": self.backend.mode,
                                  "protocol": "followup" if self.followup is not None else "original"})
            params = {
                "data_sha256": data_hash,
                "seed": self.seed,
                "device": self.backend.device_details["name"],
                "model_revision": self.model_config["revision"],
                "prompt_version": self.model_config["prompt_version"],
                "prompt_sha256": self.fingerprint["prompt_sha256"],
                "threshold": threshold,
                "threshold_source": "validation" if threshold is not None and phase != "smoke" else None,
                "warmup_ticket_ids": ",".join(row["ticket_id"] for row in self.warmup_rows()) if phase in ("test", "reproduction") else None,
                **{f"version.{key}": value for key, value in self.versions.items()},
                **{f"generation.{key}": value for key, value in self.model_config["generation"].items()},
            }
            if self.followup is not None and threshold is not None:
                params["escalation_policy"] = "preserve_rules" if system == "hybrid" else "legacy"
            self.mlflow.log_params({key: value for key, value in params.items() if value is not None})
            metrics = {"model_load_s": self.model_load_s}
            for scope, evaluation in report.items():
                for task, values in evaluation["tasks"].items():
                    metrics.update(finite_metrics({f"{scope}.{task}.{name}": value for name, value in values.items()}))
                metrics.update(finite_metrics({f"{scope}.operations.{name}": value for name, value in evaluation["operations"].items()}))
            if metrics:
                self.mlflow.log_metrics(metrics)
            self.mlflow.log_dict(json_safe(report), "report.json")
            self.mlflow.log_dict(self.fingerprint, "fingerprint.json")
            self.mlflow.log_artifacts(str(self.root / "configs"), artifact_path="configs")
            for path in artifacts:
                self.mlflow.log_artifact(str(path))
            return run.info.run_id

    def smoke(self):
        rows = self.warmup_rows()
        output = self.results / "smoke"
        self.systems["hybrid"] = self.hybrid(0.75, preserve_rule_escalation=self.followup is not None)
        runs = {}
        for name, system in self.systems.items():
            predictions = self.predict(system, rows)
            report = {"smoke": evaluate_system(rows, predictions, self.taxonomy, self.evaluation)}
            predictions_path = output / f"{name}.json"
            write_json(predictions_path, predictions)
            run_id = self.log("smoke", name, report, sha256(self.root / "data/processed/validation.csv"), artifacts=[predictions_path])
            runs[name] = {"run_id": run_id, "classification_rows": len(predictions), "operations": report["smoke"]["operations"]}
        write_json(output / "summary.json", {"mode": self.backend.mode, "load_s": self.model_load_s, "runs": runs})
        pprint({name: record["run_id"] for name, record in runs.items()})

    def validation_decisions(self):
        rows = self.validation
        rules = [self.systems["rules"](row["text"]) for row in rows]
        language_model = []
        print(f"Running LLM validation on {len(rows)} tickets", flush=True)
        for index, row in enumerate(rows, start=1):
            language_model.append(self.systems["small_llm"](row["text"]))
            if index % 25 == 0:
                print(f"Validation LLM: {index}/{len(rows)}", flush=True)
        if not any(item.llm_valid for item in language_model):
            raise RuntimeError("No LLM validation response passed the structured output schema")
        return rules, language_model

    def save_validation_predictions(self, rules, language_model):
        destination = self.results / "validation_predictions.json"
        write_json(destination, {
            "rules": [self.decision_record(row, decision, None) for row, decision in zip(self.validation, rules, strict=True)],
            "small_llm": [self.decision_record(row, decision, None) for row, decision in zip(self.validation, language_model, strict=True)],
        })
        return destination

    def validate_followup(self, rules, language_model):
        scores, reports, sensitivities, selected = validation_grid(
            self.validation, rules, language_model, self.taxonomy, self.evaluation,
            self.followup, self.experiment["cost_extension"],
        )
        path = self.results / "threshold_validation.csv"
        sensitivity_path = self.results / "cost_sensitivity.csv"
        write_table(path, scores)
        write_table(sensitivity_path, sensitivities)
        predictions = self.save_validation_predictions(rules, language_model)
        figures = save_evaluation_plots(self.results / "figures", {}, [row for row in scores if row["policy"] == "preserve_rules"])
        threshold = selected["threshold"]
        val_hash = sha256(self.root / "data/processed/validation.csv")
        run_id = self.log(
            "validation", "hybrid", {"pooled": reports[(selected["policy"], threshold)]}, val_hash,
            threshold=threshold, artifacts=[path, sensitivity_path, predictions, *figures],
        )
        selection = {
            "source": "validation", "protocol": "followup", "run_id": run_id,
            "threshold": threshold, "policy": selected["policy"],
            "legacy_threshold": self.followup["legacy_threshold"], "expected_cost": selected["expected_cost"],
            "validation_sha256": val_hash, "train_sha256": sha256(self.root / "data/processed/train.csv"),
            "fingerprint": self.fingerprint,
        }
        write_json(self.results / "validation_selection.json", selection)
        print(f"Validation threshold: {threshold:.2f} ({selection['policy']}); run_id={run_id}", flush=True)
        return selection

    def validate(self):
        rows = self.validation
        rules, language_model = self.validation_decisions()
        if self.followup is not None:
            return self.validate_followup(rules, language_model)
        ranking = self.experiment["hybrid"]["ranking"]
        tolerance = self.experiment["hybrid"]["tolerance"]
        scores = []
        best = None
        best_report = None
        thresholds = list(self.experiment["hybrid"]["threshold_grid"])
        if self.experiment["hybrid"]["include_no_rule_bypass_diagnostic"]:
            thresholds.append(None)
        for threshold in thresholds:
            hybrid = self.hybrid(threshold)
            predictions = [self.decision_record(row, hybrid.combine(rule, llm if hybrid.needs_llm(rule) else None), None)
                           for row, rule, llm in zip(rows, rules, language_model, strict=True)]
            report = evaluate_system(rows, predictions, self.taxonomy, self.evaluation)
            score = {"threshold": threshold, **report["operations"]}
            score.update({f"{task}.{metric}": value for task, values in report["tasks"].items()
                          for metric, value in values.items() if isinstance(value, (float, int))})
            score["category_macro_f1"] = report["tasks"]["category"]["macro_f1"]
            if not math.isfinite(score["critical_recall"]):
                raise ValueError("Validation has no critical examples")
            if self.experiment["cost_extension"]["enabled"]:
                score["expected_cost"] = expected_cost(rows, predictions, self.evaluation, self.experiment["cost_extension"])
            scores.append(score)
            if threshold is not None and (best is None or ranked_higher(score, best, ranking, tolerance)):
                best, best_report = score, report
        for score in scores:
            score["selected"] = score is best

        path = self.results / "threshold_validation.csv"
        write_table(path, scores)
        validation_predictions = self.save_validation_predictions(rules, language_model)
        figures = save_evaluation_plots(self.results / "figures", {}, scores)
        val_hash = sha256(self.root / "data/processed/validation.csv")
        run_id = self.log(
            "validation", "hybrid", {"pooled": best_report}, val_hash, threshold=best["threshold"],
            artifacts=[path, validation_predictions, *figures],
        )
        selection = {
            "source": "validation", "run_id": run_id, "threshold": best["threshold"],
            "validation_sha256": val_hash, "train_sha256": sha256(self.root / "data/processed/train.csv"),
            "fingerprint": self.fingerprint,
        }
        if self.experiment["cost_extension"]["enabled"]:
            cost_rank = [{"metric": "expected_cost", "order": "min"}, *ranking]
            cheapest = scores[0]
            for row in (candidate for candidate in scores[1:] if candidate["threshold"] is not None):
                if ranked_higher(row, cheapest, cost_rank, tolerance):
                    cheapest = row
            selection["cost_threshold"] = cheapest["threshold"]
        write_json(self.results / "validation_selection.json", selection)
        print(f"Validation threshold: {best['threshold']:.2f}; run_id={run_id}", flush=True)
        return selection

    def final_test(self, selection, role):
        if selection["source"] != "validation" or selection["fingerprint"] != self.fingerprint:
            raise ValueError("The validation configuration does not match this run")
        client = self.mlflow.MlflowClient()
        selected = client.get_run(selection["run_id"])
        if selected.data.tags.get("role") != "validation" or float(selected.data.params["threshold"]) != selection["threshold"]:
            raise ValueError("The selected threshold is not documented by the validation run")
        followup = self.followup is not None
        if followup and (selection.get("protocol") != "followup" or selection.get("policy") != "preserve_rules"
                         or selected.data.params.get("escalation_policy") != selection["policy"]
                         or selection["legacy_threshold"] != self.followup["legacy_threshold"]):
            raise ValueError("The rule escalation policy differs from the frozen validation selection")

        manifest_path = self.root / (self.followup["test_manifest"] if followup else self.evaluation["test_manifest"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        test_path = self.root / (self.followup["test_csv"] if followup else self.config["data"]["paths"]["processed_test"])
        expected_state = "followup_test_sealed" if followup else "test_data_sealed"
        if (manifest["state"] != expected_state or manifest["manual_review"]["status"] != "confirmed"
                or str(test_path.relative_to(self.root)) not in manifest["file_sha256"]):
            raise ValueError("The test set is not sealed and reviewed")
        for relative, expected in manifest["file_sha256"].items():
            if sha256(self.root / relative) != expected:
                raise ValueError(f"Dataset does not match the sealed hash: {relative}")
        if (selection["validation_sha256"] != manifest["file_sha256"]["data/processed/validation.csv"]
                or selection["train_sha256"] != manifest["file_sha256"]["data/processed/train.csv"]):
            raise ValueError("The validation threshold was selected on different data")

        target = self.results if role == "test" else self.results / "reproduction"
        freeze_path = self.results / "test_freeze.json"
        complete = target / "test_runs.json"
        if complete.exists():
            raise ValueError(f"This evaluation already has a completed ledger: {complete}")
        frozen = {"data_manifest_sha256": sha256(manifest_path), "selection": selection}
        if freeze_path.exists() and json.loads(freeze_path.read_text(encoding="utf-8")) != frozen:
            raise ValueError("The test protocol is already frozen with a different selection")
        if role == "reproduction" and not (self.results / "test_runs.json").exists():
            raise ValueError("Complete the original test run before reproducing it")
        write_json(freeze_path, frozen)

        test = read_csv(test_path)
        if [row["ticket_id"] for row in test] != manifest["test_ids"]:
            raise ValueError("The test IDs do not match the frozen data manifest")
        warmup = self.warmup_rows()
        thresholds = {"hybrid": selection["threshold"]}
        self.systems["hybrid"] = self.hybrid(selection["threshold"], preserve_rule_escalation=followup)
        bootstrap_config = self.experiment["bootstrap"]
        if followup:
            thresholds["hybrid_legacy"] = selection["legacy_threshold"]
            category_comparators = list(self.followup["comparison"]["category_comparators"])
            escalation_comparators = list(self.followup["comparison"]["critical_escalation_comparators"])
            if selection["threshold"] != selection["legacy_threshold"]:
                thresholds["hybrid_legacy_matched"] = selection["threshold"]
                category_comparators.append("hybrid_legacy_matched")
                escalation_comparators.append("hybrid_legacy_matched")
            for name, threshold in thresholds.items():
                if name != "hybrid":
                    self.systems[name] = self.hybrid(threshold)
            bootstrap_config = {**bootstrap_config, "primary_hybrid_comparators": category_comparators,
                                "critical_escalation_comparators": escalation_comparators}
        else:
            transfer = self.experiment["systems"]["english_transfer_diagnostic"]
            english_train = [row for row in self.training if row["language"] == "en"]
            self.systems[transfer] = TfidfLogregTriage(self.taxonomy, self.config["models"]["tfidf_logreg"], self.seed).fit(english_train)
            if "cost_threshold" in selection:
                thresholds["hybrid_cost"] = selection["cost_threshold"]
                self.systems["hybrid_cost"] = self.hybrid(thresholds["hybrid_cost"])

        checkpoint_path = target / "test_checkpoint.json"
        runs = json.loads(checkpoint_path.read_text(encoding="utf-8")) if checkpoint_path.exists() else {}
        reports, prediction_sets = {}, {}
        for name, system in self.systems.items():
            path = target / "predictions" / f"{name}.json"
            if name in runs:
                print(f"Restoring completed run for {name}", flush=True)
                predictions = json.loads(path.read_text(encoding="utf-8"))
            else:
                print(f"Evaluating {name}", flush=True)
                predictions = self.predict(system, test, warmup=warmup)
            prediction_sets[name] = predictions
            report = evaluate_slices(test, predictions, self.taxonomy, self.evaluation)
            reports[name] = report
            if name not in runs:
                write_json(path, predictions)
                runs[name] = self.log(role, name, report, sha256(test_path), threshold=thresholds.get(name), artifacts=[path, freeze_path])
                write_json(checkpoint_path, runs)

        if followup:
            assert_rule_escalations_preserved(prediction_sets["rules"], prediction_sets["hybrid"])
        bootstrap = paired_bootstrap(test, prediction_sets, self.taxonomy, self.evaluation, bootstrap_config, seed=self.seed)
        errors, disagreements = error_analysis(test, prediction_sets, self.taxonomy, self.evaluation, self.experiment["error_analysis"])
        write_table(target / "bootstrap_intervals.csv", bootstrap["intervals"])
        write_table(target / "paired_comparisons.csv", bootstrap["comparisons"])
        write_table(target / "error_cases.csv", errors)
        write_table(target / "disagreements.csv", disagreements)
        save_evaluation_plots(target / "figures", reports)
        comparison, operations = [], []
        for name, run_id in runs.items():
            metrics = client.get_run(run_id).data.metrics
            for scope in reports[name]:
                for task in self.evaluation["classification_targets"]:
                    metrics_row = {measure: metrics[f"{scope}.{task}.{measure}"] for measure in self.evaluation["metrics"]}
                    comparison.append({"system": name, "slice": scope, "target": task, "run_id": run_id, **metrics_row})
                prefix = f"{scope}.operations."
                operations.append({"system": name, "slice": scope, "run_id": run_id,
                                   **{key.removeprefix(prefix): value for key, value in metrics.items() if key.startswith(prefix)}})
        write_table(target / "comparison.csv", comparison)
        write_table(target / "operations.csv", operations)
        with self.mlflow.start_run(run_name=f"{role}:comparison"):
            self.mlflow.set_tags({"role": role, "system": "comparison", "mode": self.backend.mode,
                                  "protocol": "followup" if followup else "original"})
            self.mlflow.log_artifacts(str(target / "figures"), artifact_path="figures")
            for name in ("comparison", "operations", "bootstrap_intervals", "paired_comparisons", "error_cases", "disagreements"):
                self.mlflow.log_artifact(str(target / f"{name}.csv"))
            self.mlflow.log_dict(runs, "test_runs.json")
        write_json(complete, runs)
        checkpoint_path.unlink(missing_ok=True)


def ranked_higher(left, right, criteria, tolerance):
    for item in criteria:
        key = item["metric"]
        difference = left[key] - right[key]
        if abs(difference) > tolerance:
            return difference > 0 if item["order"] == "max" else difference < 0
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--phase", choices=("smoke", "validation", "test", "all", "reproduction"), default="all")
    parser.add_argument("--protocol", choices=("original", "followup"), default="original")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=6)
    args = parser.parse_args()
    if args.cpu_threads <= 0:
        parser.error("--cpu-threads must be positive")
    if args.protocol == "followup" and args.phase in ("all", "test", "reproduction"):
        for name in ("manifest.json", "test.csv"):
            if not (args.root / "data/followup" / name).is_file():
                parser.error("Seal the newly reviewed data before running the follow-up test. Use --phase validation for development.")
    results = args.output / "results"
    if args.phase == "all" and (results / "test_runs.json").exists():
        print(f"The evaluation is already complete: {results / 'comparison.csv'}")
        return
    frozen = (results / "test_freeze.json").exists()
    if args.phase == "validation" and frozen:
        parser.error("Use a separate output directory for validation after this experiment is frozen")
    experiment = Experiment(args.root.resolve(), args.output.resolve(), args.device, args.cpu_threads, args.protocol)
    if args.phase == "smoke":
        experiment.smoke()
    if args.phase == "validation" or (args.phase == "all" and not frozen):
        selection = experiment.validate()
    if args.phase in ("test", "reproduction") or (args.phase == "all" and frozen):
        selection = json.loads((experiment.results / "validation_selection.json").read_text(encoding="utf-8"))
    if args.phase in ("all", "test", "reproduction"):
        experiment.final_test(selection, "reproduction" if args.phase == "reproduction" else "test")


if __name__ == "__main__":
    main()
