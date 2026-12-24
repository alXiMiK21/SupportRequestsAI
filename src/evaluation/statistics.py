"""Paired cluster bootstrap for the fixed, source-stratified evaluation sets."""

from collections import defaultdict
from collections.abc import Mapping

import numpy as np

from src.evaluation.metrics import (
    Rows,
    align_predictions,
    divide,
    flag,
    label_spaces,
    quality_metrics,
    slice_indices,
    target_codes,
)


def _family_draws(gold_rows: Rows, family_field: str, strata_fields: list[str],
                  iterations: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    families: dict[str, int] = {}
    family_strata = defaultdict(set)
    membership = np.empty(len(gold_rows), dtype=np.intp)
    for index, row in enumerate(gold_rows):
        family = row[family_field]
        if not family:
            raise ValueError("Missing scenario family ID in bootstrap input")
        family_number = families.setdefault(family, len(families))
        membership[index] = family_number
        family_strata[family_number].add(tuple(row[key] for key in strata_fields))

    strata_members = defaultdict(list)
    for family_number, values in family_strata.items():
        # A family spanning strata is sampled as a unit in its own stratum.
        key = next(iter(values)) if len(values) == 1 else None
        strata_members[key].append(family_number)

    rng = np.random.default_rng(seed)
    counts = np.zeros((iterations, len(families)), dtype=np.int64)
    for members in strata_members.values():
        size = len(members)
        counts[:, members] = rng.multinomial(size, np.full(size, 1 / size), size=iterations)
    return membership, counts


def _stratum_tasks(gold: Rows, predictions: Rows, membership: np.ndarray, draws: np.ndarray,
                   spaces: Mapping, critical_field: str, zero_division: int, include_escalation: bool):
    for target, (labels, abstention) in spaces.items():
        height = len(labels)
        width = height + 1
        bins = target_codes(gold, predictions, target, labels, abstention)
        per_family = np.zeros((draws.shape[1], height * width), dtype=np.int64)
        np.add.at(per_family, (membership, bins), 1)
        sample_counts = (draws @ per_family).reshape(-1, height, width)
        point_counts = per_family.sum(axis=0).reshape(height, width)
        sample_metrics = quality_metrics(sample_counts, zero_division)
        point_metrics = quality_metrics(point_counts, zero_division)
        for metric, values in sample_metrics.items():
            yield target, metric, float(point_metrics[metric]), values

    true_critical = np.array([flag(row[critical_field]) for row in gold], dtype=np.int64)
    flagged = np.array([flag(row[critical_field]) for row in predictions], dtype=np.int64)
    per_family_critical = np.zeros((draws.shape[1], 2), dtype=np.int64)
    np.add.at(per_family_critical[:, 0], membership, true_critical * flagged)
    np.add.at(per_family_critical[:, 1], membership, true_critical)
    critical_counts = draws @ per_family_critical
    detected, gold_count = per_family_critical.sum(axis=0)
    yield critical_field, "critical_recall", float(divide(detected, gold_count)), divide(critical_counts[:, 0], critical_counts[:, 1])
    if include_escalation:
        escalated = np.array([flag(row["escalation_required"]) for row in predictions], dtype=np.int64)
        per_family_escalated = np.zeros(draws.shape[1], dtype=np.int64)
        np.add.at(per_family_escalated, membership, true_critical * escalated)
        yield "escalation", "critical_escalation_recall", float(divide(per_family_escalated.sum(), gold_count)), divide(
            draws @ per_family_escalated, critical_counts[:, 1],
        )


def _interval(samples: np.ndarray, confidence: float) -> dict:
    finite = samples[np.isfinite(samples)]
    tail = (1.0 - confidence) / 2
    lower, upper = np.quantile(finite, [tail, 1 - tail]) if finite.size else (np.nan, np.nan)
    return {"confidence": confidence, "lower": float(lower), "upper": float(upper),
            "valid_iterations": int(finite.size), "iterations": int(samples.size)}


def paired_bootstrap(gold_rows: Rows, predictions_by_system: Mapping[str, Rows], taxonomy: Mapping,
                     evaluation: Mapping, bootstrap: Mapping, seed: int = 42) -> dict:
    """Use one family resampling plan across all systems and projected source slices."""
    iterations = bootstrap["iterations"]
    confidence = bootstrap["confidence"]
    family_confidence = bootstrap["primary_familywise_confidence"]
    if iterations < 1 or not (0 < confidence < 1 and 0 < family_confidence < 1):
        raise ValueError("Invalid bootstrap iterations or confidence")
    if bootstrap.get("mixed_stratum_policy", "keep_together") != "keep_together":
        raise ValueError("Unsupported bootstrap policy for mixed families")
    gold_rows = list(gold_rows)
    aligned = {system: align_predictions(gold_rows, rows, evaluation["id_column"])
               for system, rows in predictions_by_system.items()}
    spaces = label_spaces(taxonomy, evaluation)
    critical_field = evaluation["critical_target"]
    membership, draws = _family_draws(gold_rows, bootstrap["unit"], bootstrap["strata"], iterations, seed)

    intervals = []
    escalation_comparators = bootstrap.get("critical_escalation_comparators", [])
    paired_metrics = {bootstrap["primary_metric"]: bootstrap["primary_hybrid_comparators"]}
    if escalation_comparators:
        paired_metrics["critical_escalation_recall"] = escalation_comparators
    primary = {metric: {} for metric in paired_metrics}
    for slice_name, indices in slice_indices(gold_rows, evaluation).items():
        gold = [gold_rows[i] for i in indices]
        members = membership[np.asarray(indices, dtype=np.intp)]
        metadata = {"slice": slice_name, "n": len(indices), "n_families": int(np.unique(members).size),
                    "n_critical": sum(flag(row[critical_field]) for row in gold)}
        for name, rows in aligned.items():
            predictions = [rows[i] for i in indices]
            for target, metric, estimate, values in _stratum_tasks(
                gold, predictions, members, draws, spaces, critical_field,
                evaluation.get("zero_division", 0), bool(escalation_comparators),
            ):
                intervals.append({"system": name, "target": target, "metric": metric, "estimate": estimate,
                                  **metadata, **_interval(values, confidence)})
                paired_key = metric if target == "escalation" else f"{target}_{metric}"
                if slice_name == "pooled" and paired_key in primary:
                    primary[paired_key][name] = (estimate, values, metadata)

    comparisons = []
    for metric, comparators in paired_metrics.items():
        estimates = primary[metric]
        if "hybrid" not in estimates or not comparators:
            continue
        hybrid_estimate, hybrid_samples, metadata = estimates["hybrid"]
        adjusted_confidence = 1 - (1 - family_confidence) / len(comparators)
        for comparator in comparators:
            if comparator not in estimates:
                continue
            baseline_estimate, baseline_samples, _ = estimates[comparator]
            differences = hybrid_samples - baseline_samples
            for adjustment, level in (("none", confidence), ("bonferroni", adjusted_confidence)):
                comparisons.append({"system": "hybrid", "comparator": comparator, "metric": metric,
                                    "estimate": hybrid_estimate - baseline_estimate, "adjustment": adjustment,
                                    **metadata, **_interval(differences, level)})
    return {"intervals": intervals, "comparisons": comparisons}
