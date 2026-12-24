import math
import unittest

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from src.evaluation.metrics import error_analysis, evaluate_slices, evaluate_system, expected_cost
from src.evaluation.statistics import _family_draws, paired_bootstrap


TAXONOMY = {
    "categories": ["network", "access"],
    "priorities": ["low", "critical"],
    "team_by_category": {"network": "network_operations", "access": "identity_access"},
}
EVALUATION = {
    "id_column": "ticket_id",
    "classification_targets": ["category", "priority", "responsible_team"],
    "critical_target": "is_critical",
    "abstention_values": {"category": "unknown", "priority": "unknown", "responsible_team": "service_desk"},
    "zero_division": 0,
    "slices": [{"name": "pooled"}, {"name": "en", "language": "en"}, {"name": "absent", "language": "fr"}],
}
BOOTSTRAP = {
    "iterations": 100,
    "confidence": 0.95,
    "primary_familywise_confidence": 0.95,
    "primary_metric": "category_macro_f1",
    "primary_hybrid_comparators": ["rules", "small_llm"],
    "unit": "scenario_family_id",
    "strata": ["source", "language"],
    "mixed_stratum_policy": "keep_together",
}


def make_fixture():
    gold = [
        {"ticket_id": "demo-a", "text": "No Wi-Fi on one device", "category": "network", "priority": "low",
         "responsible_team": "network_operations", "is_critical": "False", "language": "en", "source": "demo",
         "scenario_family_id": "a"},
        {"ticket_id": "demo-b", "text": "Выход из строя общего входа", "category": "access", "priority": "critical",
         "responsible_team": "identity_access", "is_critical": "True", "language": "ru", "source": "demo",
         "scenario_family_id": "b"},
    ]
    predictions = [
        {**gold[0], "escalation_required": False, "latency_s": 0.1, "llm_called": False, "branch": "rules",
         "rule_covered": True},
        {**gold[1], "category": "unknown", "responsible_team": "service_desk", "escalation_required": True,
         "latency_s": 0.3, "llm_called": True, "llm_valid": False, "branch": "fallback", "rule_covered": False},
    ]
    return gold, predictions


class EvaluationTests(unittest.TestCase):
    def test_abstention_counts_as_error_for_only_the_affected_targets(self):
        gold, predictions = make_fixture()
        report = evaluate_system(gold, list(reversed(predictions)), TAXONOMY, EVALUATION)
        self.assertEqual(report["n"], 2)
        self.assertEqual(report["tasks"]["category"]["accuracy"], 0.5)
        self.assertEqual(report["tasks"]["priority"]["accuracy"], 1.0)
        self.assertEqual(report["confusion_matrices"]["category"]["counts"], [[1, 0, 0], [0, 0, 1]])
        self.assertEqual(report["confusion_matrices"]["category"]["row_normalized"], [[1, 0, 0], [0, 0, 1]])
        _, _, expected_f1, _ = precision_recall_fscore_support(
            ["network", "access"], ["network", "unknown"], labels=TAXONOMY["categories"], zero_division=0,
        )
        self.assertEqual(report["tasks"]["category"]["macro_f1"], float(expected_f1.mean()))
        operations = report["operations"]
        self.assertEqual(operations["critical_recall"], 1.0)
        self.assertEqual(operations["abstention_rate"], 0.5)
        self.assertEqual(operations["llm_invalid_rate"], 1.0)
        self.assertEqual(operations["rule_coverage"], 0.5)
        self.assertAlmostEqual(operations["latency_s_mean"], 0.2)
        self.assertEqual(operations["branches"]["fallback"]["llm_call_count"], 1)

    def test_escalation_does_not_increment_critical_recall(self):
        gold, predictions = make_fixture()
        predictions[1].update(priority="unknown", is_critical=False)
        reports = evaluate_slices(gold, predictions, TAXONOMY, EVALUATION)
        self.assertEqual(reports["pooled"]["operations"]["critical_recall"], 0.0)
        self.assertEqual(reports["pooled"]["operations"]["critical_without_escalation_count"], 0)
        self.assertTrue(math.isnan(reports["en"]["operations"]["critical_recall"]))
        self.assertTrue(math.isnan(reports["absent"]["tasks"]["category"]["macro_f1"]))

    def test_id_coverage_is_mandatory(self):
        gold, predictions = make_fixture()
        with self.assertRaisesRegex(ValueError, "Repeated"):
            evaluate_system(gold, [predictions[0], predictions[0]], TAXONOMY, EVALUATION)
        with self.assertRaisesRegex(ValueError, "1 missing"):
            evaluate_system(gold, predictions[:1], TAXONOMY, EVALUATION)

    def test_bootstrap_uses_paired_draws_and_excludes_undefined_critical_rates(self):
        gold, predicted = make_fixture()
        mapping = {name: predicted for name in ("hybrid", "rules", "small_llm")}
        report = paired_bootstrap(gold, mapping, TAXONOMY, EVALUATION, BOOTSTRAP)
        self.assertEqual(len(report["comparisons"]), 4)
        for interval in report["comparisons"]:
            self.assertEqual((interval["estimate"], interval["lower"], interval["upper"]), (0, 0, 0))
            self.assertEqual(interval["confidence"], 0.975 if interval["adjustment"] == "bonferroni" else 0.95)
        critical = next(row for row in report["intervals"] if row["slice"] == "en" and row["metric"] == "critical_recall")
        self.assertEqual(critical["valid_iterations"], 0)
        self.assertTrue(math.isnan(critical["estimate"]))

    def test_followup_bootstrap_distinguishes_human_escalation_from_critical_label(self):
        gold, followup = make_fixture()
        followup[1].update(priority="unknown", is_critical=False)
        legacy = [dict(row) for row in followup]
        legacy[1]["escalation_required"] = False
        bootstrap = {**BOOTSTRAP, "critical_escalation_comparators": ["hybrid_legacy"]}
        report = paired_bootstrap(gold, {"hybrid": followup, "hybrid_legacy": legacy}, TAXONOMY, EVALUATION, bootstrap)
        comparison = next(row for row in report["comparisons"] if row["metric"] == "critical_escalation_recall")
        self.assertEqual((comparison["estimate"], comparison["lower"], comparison["upper"]), (1, 1, 1))
        critical = next(row for row in report["intervals"] if row["system"] == "hybrid" and row["slice"] == "pooled"
                        and row["metric"] == "critical_recall")
        self.assertEqual(critical["estimate"], 0)

    def test_mixed_families_remain_together(self):
        gold, _ = make_fixture()
        gold[1]["scenario_family_id"] = "a"
        gold.append({**gold[0], "scenario_family_id": "b", "ticket_id": "demo-3"})
        membership, draws = _family_draws(gold, "scenario_family_id", ["source", "language"], 20, 42)
        self.assertEqual(membership.tolist(), [0, 0, 1])
        np.testing.assert_array_equal(draws, np.ones((20, 2)))

    def test_cost_and_evidence_respond_to_observed_errors(self):
        gold, predictions = make_fixture()
        predictions[1].update(priority="low", is_critical=False, escalation_required=False)
        cost = {"priority_order": ["low", "critical"], "category_error_weight": {"network": 3, "access": 3},
                "priority_abstention": 2, "priority_overestimate_per_step": 1, "priority_underestimate_per_step": 2,
                "critical_without_escalation": 12, "human_escalation": 1, "llm_call": 0.1}
        self.assertAlmostEqual(expected_cost(gold, predictions, EVALUATION, cost), 8.55)
        variants = {"rules": predictions, "small_llm": [{**row, "escalation_required": True} for row in gold]}
        errors, disagreements = error_analysis(gold, variants, TAXONOMY, EVALUATION,
                                              {"systems": list(variants), "target_unique_tickets": 40})
        self.assertEqual([row["ticket_id"] for row in errors], ["demo-b"])
        self.assertEqual(len(disagreements), 2)
        self.assertIn("критичное обращение без эскалации", errors[0]["routing_consequence"])


if __name__ == "__main__":
    unittest.main()
