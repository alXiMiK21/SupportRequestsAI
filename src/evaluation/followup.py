"""Compare escalation policies on development data before testing a new holdout."""

from src.evaluation.metrics import evaluate_system, expected_cost, flag
from src.hybrid import HybridTriage


def _choose(scores, order):
    def rank(row):
        return tuple(round(row[item["metric"]], 12) * (1 if item["order"] == "min" else -1)
                     for item in order)

    eligible = [row for row in scores if row["policy"] == "preserve_rules" and row["rule_escalations_lost"] == 0]
    if not eligible:
        raise ValueError("No validation configuration preserves every rule escalation")
    return min(eligible, key=rank)


def assert_rule_escalations_preserved(rule_predictions, hybrid_predictions):
    rules = {row["ticket_id"]: flag(row["escalation_required"]) for row in rule_predictions}
    hybrid = {row["ticket_id"]: flag(row["escalation_required"]) for row in hybrid_predictions}
    if len(rules) != len(rule_predictions) or len(hybrid) != len(hybrid_predictions) or rules.keys() != hybrid.keys():
        raise ValueError("The escalation comparison requires the same unique ticket IDs")
    if any(escalated and not hybrid[ticket] for ticket, escalated in rules.items()):
        raise ValueError("The follow-up hybrid discarded at least one escalation from rules")


def validation_grid(gold, rules, llm, taxonomy, evaluation, config, weights):
    scores, reports, per_weight = [], {}, []
    if not any(flag(row[evaluation["critical_target"]]) for row in gold):
        raise ValueError("The development validation set has no critical examples")

    for policy in ("legacy", "preserve_rules"):
        for threshold in config["thresholds"]:
            preserve = policy == "preserve_rules"
            router = HybridTriage(taxonomy, None, None, threshold, preserve_rule_escalation=preserve)
            predictions = []
            lost, lost_critical = 0, 0
            for row, rule, language_model in zip(gold, rules, llm, strict=True):
                decision = router.combine(rule, language_model if router.needs_llm(rule) else None)
                predictions.append({"ticket_id": row["ticket_id"], **decision.as_record()})
                dropped = rule.result.escalation_required and not decision.result.escalation_required
                lost += dropped
                lost_critical += dropped and flag(row[evaluation["critical_target"]])
            if preserve and lost:
                raise ValueError("The follow-up hybrid discarded at least one escalation from rules")

            report = evaluate_system(gold, predictions, taxonomy, evaluation)
            score = {
                "policy": policy, "threshold": threshold, **report["operations"],
                "category_macro_f1": report["tasks"]["category"]["macro_f1"],
                "rule_escalations_lost": lost, "critical_rule_escalations_lost": lost_critical,
                "expected_cost": expected_cost(gold, predictions, evaluation, weights),
            }
            scores.append(score)
            reports[(policy, threshold)] = report
            for penalty in config["cost_sensitivity_critical_miss"]:
                per_weight.append({
                    **{key: score[key] for key in (
                        "policy", "threshold", "critical_without_escalation_count", "escalation_count",
                        "llm_call_count", "category_macro_f1", "rule_escalations_lost",
                    )},
                    "critical_without_escalation_weight": penalty,
                    "expected_cost": expected_cost(gold, predictions, evaluation, weights | {"critical_without_escalation": penalty}),
                })

    order = config["selection_order"]
    choice = _choose(scores, order)
    for row in scores:
        row["selected"] = row is choice
    for penalty in config["cost_sensitivity_critical_miss"]:
        group = [row for row in per_weight if row["critical_without_escalation_weight"] == penalty]
        best = _choose(group, order)
        for row in group:
            row["selected"] = row is best
    return scores, reports, per_weight, choice
