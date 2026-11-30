"""Behavior of train-only ticket classification baselines."""

import unittest
from pathlib import Path

import yaml

from src.baseline.classifiers import MajorityTriage, TfidfLogregTriage
from src.preprocessing.text import normalize_text


ROOT = Path(__file__).resolve().parents[1]
TAXONOMY = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))["taxonomy"]
CONFIG = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.majority = MajorityTriage(TAXONOMY, CONFIG["majority"])
        self.tfidf = TfidfLogregTriage(TAXONOMY, CONFIG["tfidf_logreg"])
        self.train = [
            {"text": "DNS не работает, общий DNS недоступен", "category": "network", "priority": "critical"},
            {"text": "Общий DNS не работает, отказал DNS", "category": "network", "priority": "critical"},
            {"text": "Принтер скрипит, принтер пока печатает", "category": "hardware", "priority": "low"},
            {"text": "Принтер пока печатает, скрипит принтер", "category": "hardware", "priority": "low"},
        ]

    def test_majority_ties_use_taxonomy_order(self):
        answer = self.majority.fit(iter(self.train))("DNS не работает")
        self.assertEqual(answer.result.category, "hardware")
        self.assertEqual(answer.result.priority, "low")
        self.assertEqual(answer.result.responsible_team, TAXONOMY["team_by_category"]["hardware"])
        self.assertEqual(answer.result.confidence, 0.5)

    def test_tfidf_probability_and_critical_routing(self):
        answer = self.tfidf.fit(iter(self.train))("Общий DNS не работает")
        self.assertEqual(answer.result.category, "network")
        self.assertEqual(answer.result.priority, "critical")
        self.assertTrue(answer.result.is_critical)
        self.assertTrue(answer.result.escalation_required)
        category_p = answer.trace["probabilities"]["category"]
        priority_p = answer.trace["probabilities"]["priority"]
        self.assertAlmostEqual(sum(category_p.values()), 1.0)
        self.assertAlmostEqual(sum(priority_p.values()), 1.0)
        self.assertAlmostEqual(answer.result.confidence, min(category_p["network"], priority_p["critical"]))

    def test_empty_input_abstains_for_both(self):
        for model in (self.majority, self.tfidf):
            with self.subTest(model=type(model).__name__):
                result = model.fit(self.train)(" \n\t").result
                self.assertEqual(result.category, TAXONOMY["unknown_category"])
                self.assertEqual(result.priority, TAXONOMY["unknown_priority"])
                self.assertEqual(result.responsible_team, TAXONOMY["fallback_team"])
                self.assertTrue(result.escalation_required)

    def test_validation_rows_cannot_replace_fitted_training_state(self):
        for model in (self.majority, self.tfidf):
            with self.subTest(model=type(model).__name__):
                model.fit(self.train)
                original = model("DNS не работает").result
                with self.assertRaisesRegex(ValueError, "training split"):
                    model.fit([{**self.train[0], "split": "validation"}])
                self.assertEqual(model("DNS не работает").result, original)

    def test_single_observed_label_stays_predictable(self):
        answer = self.tfidf.fit(self.train[:1])("Другой текст")
        self.assertEqual(answer.result.category, "network")
        self.assertEqual(answer.result.priority, "critical")
        self.assertEqual(answer.result.confidence, 1.0)

    def test_normalization_preserves_negation_numbers_and_punctuation(self):
        self.assertEqual(normalize_text("  НЕ\tвходит: 0x80070005\n "), "не входит: 0x80070005")


if __name__ == "__main__":
    unittest.main()
