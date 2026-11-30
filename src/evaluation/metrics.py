"""Score triage predictions and preserve ticket-level evidence for error review."""

from collections.abc import Mapping, Sequence

import numpy as np


Rows = Sequence[Mapping]


def align_predictions(gold_rows: Rows, prediction_rows: Rows, id_column: str) -> list[Mapping]:
    """Require exact ID coverage and return predictions in the original gold order."""
    gold_ids = [row[id_column] for row in gold_rows]
    predictions = {row[id_column]: row for row in prediction_rows}
    if len(set(gold_ids)) != len(gold_ids) or len(predictions) != len(prediction_rows):
        raise ValueError("Repeated ticket IDs in evaluation data")
    if set(gold_ids) != predictions.keys():
        missing = set(gold_ids) - predictions.keys()
        extra = predictions.keys() - set(gold_ids)
        raise ValueError(f"Prediction IDs differ from gold: {len(missing)} missing, {len(extra)} extra")
    return [predictions[ticket_id] for ticket_id in gold_ids]


def slice_indices(gold_rows: Rows, evaluation: Mapping) -> dict[str, list[int]]:
    return {
        spec["name"]: [
            i for i, row in enumerate(gold_rows)
            if all(row.get(field) == value for field, value in spec.items() if field != "name")
        ]
        for spec in evaluation["slices"]
    }


def label_spaces(taxonomy: Mapping, evaluation: Mapping) -> dict[str, tuple[list[str], str]]:
    labels = {
        "category": taxonomy["categories"],
        "priority": taxonomy["priorities"],
        "responsible_team": list(dict.fromkeys(taxonomy["team_by_category"].values())),
    }
    return {
        target: (list(labels[target]), evaluation["abstention_values"][target])
        for target in evaluation["classification_targets"]
    }


def target_codes(gold: Rows, predictions: Rows, target: str, labels: list[str], abstention: str) -> np.ndarray:
    """Encode the cells of a rectangular true-label by predicted-label matrix."""
    truth_index = {label: index for index, label in enumerate(labels)}
    pred_index = {**truth_index, abstention: len(labels)}
    width = len(pred_index)
    try:
        return np.fromiter(
            (truth_index[actual[target]] * width + pred_index[pred[target]]
             for actual, pred in zip(gold, predictions, strict=True)),
            dtype=np.intp,
        )
    except KeyError as exc:
        raise ValueError(f"Invalid gold or predicted label for {target}: {exc}") from exc


def divide(numerator, denominator, *, default=np.nan):
    result = np.full_like(numerator, default, dtype=float)
    return np.divide(numerator, denominator, out=result, where=np.asarray(denominator) != 0)


def quality_metrics(counts: np.ndarray, zero_division: int = 0) -> dict[str, np.ndarray]:
    """Compute fixed-label scores for one matrix or a batch of bootstrap matrices."""
    classes = counts.shape[-2]
    class_columns = counts[..., :classes]
    correct = np.diagonal(class_columns, axis1=-2, axis2=-1)
    support = counts.sum(axis=-1)
    predicted = class_columns.sum(axis=-2)
    total = support.sum(axis=-1)

    precision = divide(correct, predicted, default=zero_division)
    recall = divide(correct, support, default=zero_division)
    f1 = divide(2 * correct, support + predicted, default=zero_division)
    return {
        "accuracy": divide(correct.sum(axis=-1), total),
        "macro_precision": np.where(total, precision.mean(axis=-1), np.nan),
        "macro_recall": np.where(total, recall.mean(axis=-1), np.nan),
        "macro_f1": np.where(total, f1.mean(axis=-1), np.nan),
        "weighted_f1": divide((f1 * support).sum(axis=-1), total),
    }


def flag(value) -> bool:
    """Read native flags and their CSV representation without truthy string coercion."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.casefold() in ("true", "false"):
        return value.casefold() == "true"
    raise ValueError(f"Expected a boolean decision flag, got {value!r}")


def _proportion(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def _latency_report(predictions: Rows) -> dict:
    durations = np.asarray([row["latency_s"] for row in predictions if row.get("latency_s") is not None], dtype=float)
    durations = durations[~np.isnan(durations)]
    if np.any(~np.isfinite(durations) | (durations < 0)):
        raise ValueError("Latency must be a finite, nonnegative number of seconds")
    return {
        "latency_count": int(durations.size),
        "latency_s_mean": float(durations.mean()) if durations.size else float("nan"),
        "latency_s_median": float(np.median(durations)) if durations.size else float("nan"),
        "latency_s_p95": float(np.quantile(durations, 0.95)) if durations.size else float("nan"),
    }


def _operations(gold: Rows, predictions: Rows, evaluation: Mapping) -> dict:
    n = len(gold)
    critical_field = evaluation["critical_target"]
    truth = [flag(row[critical_field]) for row in gold]
    called = [flag(row.get("llm_called") or False) for row in predictions]
    escalated = [flag(row["escalation_required"]) for row in predictions]
    predicted_critical = [flag(row[critical_field]) for row in predictions]
    refusals = sum(any(row[target] == evaluation["abstention_values"][target]
                       for target in evaluation["classification_targets"]) for row in predictions)
    n_critical = sum(truth)
    n_called = sum(called)
    detected = sum(actual and prediction for actual, prediction in zip(truth, predicted_critical))
    unhandled = sum(actual and not escalation for actual, escalation in zip(truth, escalated))
    noncritical_escalated = sum(not actual and escalation for actual, escalation in zip(truth, escalated))
    rule_observations = [flag(row["rule_covered"]) for row in predictions if row.get("rule_covered") is not None]
    checked_llm = [flag(row["llm_valid"]) for row, used in zip(predictions, called)
                   if used and row.get("llm_valid") is not None]
    branches: dict[str, list[Mapping]] = {}
    for row in predictions:
        branches.setdefault(row.get("branch") or "unspecified", []).append(row)
    return {
        "critical_count": n_critical,
        "critical_detected_count": detected,
        "critical_missed_count": n_critical - detected,
        "critical_predicted_count": sum(predicted_critical),
        "critical_recall": _proportion(detected, n_critical),
        "critical_without_escalation_count": unhandled,
        "noncritical_escalation_count": noncritical_escalated,
        "escalation_count": sum(escalated),
        "escalation_rate": _proportion(sum(escalated), n),
        "abstention_count": refusals,
        "abstention_rate": _proportion(refusals, n),
        "llm_call_count": n_called,
        "llm_call_rate": _proportion(n_called, n),
        "llm_validation_count": len(checked_llm),
        "llm_invalid_count": len(checked_llm) - sum(checked_llm),
        "llm_invalid_rate": (_proportion(len(checked_llm) - sum(checked_llm), n_called)
                             if len(checked_llm) == n_called else float("nan")),
        "rule_coverage_count": sum(rule_observations),
        "rule_observation_count": len(rule_observations),
        "rule_coverage": _proportion(sum(rule_observations), n) if rule_observations else float("nan"),
        **_latency_report(predictions),
        "branches": {name: {"n": len(rows), "llm_call_count": sum(flag(row.get("llm_called") or False) for row in rows),
                            **_latency_report(rows)} for name, rows in branches.items()},
    }


def _evaluate_aligned(gold: Rows, prediction: Rows, taxonomy: Mapping, evaluation: Mapping) -> dict:
    tasks = {}
    matrices = {}
    for target, (labels, abstention) in label_spaces(taxonomy, evaluation).items():
        height = len(labels)
        width = height + 1
        codes = target_codes(gold, prediction, target, labels, abstention)
        counts = np.bincount(codes, minlength=height * width).reshape(height, width)
        support = counts.sum(axis=-1)
        abstained = int(counts[:, -1].sum())
        tasks[target] = {
            **{name: float(value) for name, value in quality_metrics(counts, evaluation.get("zero_division", 0)).items()},
            "support": dict(zip(labels, support.tolist(), strict=True)),
            "abstention_count": abstained,
            "abstention_rate": _proportion(abstained, len(gold)),
        }
        matrices[target] = {
            "true_labels": labels,
            "prediction_labels": [*labels, abstention],
            "counts": counts.tolist(),
            "row_normalized": divide(counts, support[:, None], default=0.0).tolist(),
        }
    return {"n": len(gold), "tasks": tasks, "operations": _operations(gold, prediction, evaluation),
            "confusion_matrices": matrices}


def evaluate_system(gold_rows: Rows, prediction_rows: Rows, taxonomy: Mapping, evaluation: Mapping) -> dict:
    matching = align_predictions(gold_rows, prediction_rows, evaluation["id_column"])
    return _evaluate_aligned(gold_rows, matching, taxonomy, evaluation)


def evaluate_slices(gold_rows: Rows, prediction_rows: Rows, taxonomy: Mapping, evaluation: Mapping) -> dict:
    matching = align_predictions(gold_rows, prediction_rows, evaluation["id_column"])
    return {
        name: _evaluate_aligned([gold_rows[i] for i in indices], [matching[i] for i in indices], taxonomy, evaluation)
        for name, indices in slice_indices(gold_rows, evaluation).items()
    }


def expected_cost(gold_rows: Rows, prediction_rows: Rows, evaluation: Mapping, cost: Mapping) -> float:
    """Calculate the prespecified per-ticket loss for the optional validation objective."""
    ranks = {priority: index for index, priority in enumerate(cost["priority_order"])}
    aligned = align_predictions(gold_rows, prediction_rows, evaluation["id_column"])
    total = 0.0
    for actual, pred in zip(gold_rows, aligned, strict=True):
        escalate = flag(pred["escalation_required"])
        total += cost["category_error_weight"][actual["category"]] * (pred["category"] != actual["category"])
        if pred["priority"] == evaluation["abstention_values"]["priority"]:
            total += cost["priority_abstention"]
        else:
            difference = ranks[pred["priority"]] - ranks[actual["priority"]]
            total += (max(0, difference) * cost["priority_overestimate_per_step"]
                      + max(0, -difference) * cost["priority_underestimate_per_step"])
        if flag(actual[evaluation["critical_target"]]) and not escalate:
            total += cost["critical_without_escalation"]
        total += escalate * cost["human_escalation"] + flag(pred.get("llm_called") or False) * cost["llm_call"]
    return _proportion(total, len(gold_rows))


def _case_diagnostic(actual: Mapping, prediction: Mapping, differing: list[str], critical_field: str, abstentions: Mapping):
    if flag(actual[critical_field]) and not flag(prediction[critical_field]):
        return ("пропуск критичности", "Критичность не распознана.",
                "Сверить сигналы масштаба, срока и продолжающегося воздействия с эталоном.")
    if prediction.get("llm_valid") is not None and not flag(prediction["llm_valid"]):
        return ("проверка ответа LLM", "Ответ LLM отклонён на этапе валидации.",
                "Проверить, связано ли отклонение с форматом, допустимыми значениями или сбоем генерации.")
    if any(prediction[field] == abstention for field, abstention in abstentions.items()):
        return ("отказ от метки", "Для части полей использовано значение отказа.",
                "Сверить, хватает ли явных фактов для решения по неизвестным полям.")
    if "category" in differing:
        return ("расхождение категории", "Предложена другая предметная категория.",
                "Проверить основной симптом и разграничение близких категорий.")
    if "priority" in differing:
        return ("расхождение приоритета", "Предложен другой приоритет.",
                "Сверить оценку масштаба, срока и наличия рабочего обхода.")
    return ("расхождение маршрута", "Предложена другая группа.",
            "Проверить применение таблицы маршрутизации к категории.")


def error_analysis(gold_rows: Rows, predictions_by_system: Mapping[str, Rows], taxonomy: Mapping,
                   evaluation: Mapping, error_config: Mapping) -> tuple[list[dict], list[dict]]:
    """Produce reproducible observed errors and disagreements for the qualitative review."""
    id_column = evaluation["id_column"]
    systems = error_config["systems"]
    predictions = {name: align_predictions(gold_rows, predictions_by_system[name], id_column) for name in systems}
    critical_field = evaluation["critical_target"]
    fields = [*label_spaces(taxonomy, evaluation), critical_field]
    compare = [*fields, "escalation_required"]
    errors = []
    disagreements = []
    for i, actual in enumerate(gold_rows):
        row = {id_column: actual[id_column], "text": actual["text"], "source": actual.get("source"),
               "language": actual.get("language"), **{f"gold_{key}": actual[key] for key in fields}}
        diagnoses = []
        correct = []
        consequences = []
        decisions = []
        for name, series in predictions.items():
            prediction = series[i]
            differing = [key for key in fields if (flag(prediction[key]) != flag(actual[key])
                         if key == critical_field else prediction[key] != actual[key])]
            escalated = flag(prediction["escalation_required"])
            decisions.append(tuple(flag(prediction[key]) if key in (critical_field, "escalation_required")
                                   else prediction[key] for key in compare))
            row.update({f"{name}_{key}": prediction[key] for key in compare})
            row.update({f"{name}_branch": prediction.get("branch"), f"{name}_reason": prediction.get("reason"),
                        f"{name}_explanation": prediction.get("explanation"),
                        f"{name}_llm_valid": prediction.get("llm_valid"),
                        f"{name}_suspected_critical": prediction.get("suspected_critical"),
                        f"{name}_differing_fields": ", ".join(differing)})
            if differing:
                diagnoses.append(_case_diagnostic(actual, prediction, differing, critical_field, evaluation["abstention_values"]))
                if prediction["responsible_team"] != actual["responsible_team"]:
                    consequences.append(f"{name}: маршрут {prediction['responsible_team']} вместо {actual['responsible_team']}")
                if prediction["priority"] != actual["priority"]:
                    consequences.append(f"{name}: приоритет {prediction['priority']} вместо {actual['priority']}")
            else:
                correct.append(name)
            if flag(actual[critical_field]) and not escalated:
                consequences.append(f"{name}: критичное обращение без эскалации")

        row["systems_matching_gold"] = ", ".join(correct)
        row["routing_consequence"] = ". ".join(consequences)
        if len(set(decisions)) > 1:
            disagreements.append(row)
        if diagnoses:
            types = list(dict.fromkeys(item[0] for item in diagnoses))
            errors.append({**row, "error_types": ", ".join(types),
                           "observed_evidence": " ".join(dict.fromkeys(item[1] for item in diagnoses)),
                           "improvement_hypothesis": " ".join(dict.fromkeys(item[2] for item in diagnoses)),
                           "error_systems": len(diagnoses)})
    # Keep a range of observed errors without discarding the critical cases first.
    def error_order(row):
        return "пропуск критичности" not in row["error_types"], -row["error_systems"], row[id_column]

    errors.sort(key=error_order)
    limit = error_config["target_unique_tickets"]
    keep = [row for row in errors if "пропуск критичности" in row["error_types"]][:limit]
    seen_types = {kind for row in keep for kind in row["error_types"].split(", ")}
    for row in errors:
        kinds = set(row["error_types"].split(", "))
        if len(keep) < limit and "пропуск критичности" not in kinds and kinds - seen_types:
            keep.append(row)
            seen_types.update(kinds)
    kept_ids = {row[id_column] for row in keep}
    keep.extend(row for row in errors if row[id_column] not in kept_ids)
    return keep[:limit], disagreements
