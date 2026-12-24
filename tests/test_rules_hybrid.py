from pathlib import Path
import unittest

import yaml

from src.hybrid import HybridTriage
from src.rules import RuleTriage
from src.schemas.result import make_decision


ROOT = Path(__file__).resolve().parents[1]


class RuleAndHybridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.taxonomy = yaml.safe_load((ROOT / "configs/data.yaml").read_text(encoding="utf-8"))["taxonomy"]
        config = yaml.safe_load((ROOT / "configs/rules.yaml").read_text(encoding="utf-8"))
        cls.rules = RuleTriage(cls.taxonomy, config)

    def test_forward_chain_derives_critical_from_ongoing_shared_outage(self):
        prediction = self.rules("По всему кампусу VPN недоступен прямо сейчас. Сотрудники не могут работать.")
        self.assertEqual((prediction.result.category, prediction.result.priority), ("network", "critical"))
        self.assertTrue(prediction.result.escalation_required)
        trace = prediction.trace
        self.assertIn("broad_scope", trace["input_facts"])
        firings = [item["rule_id"] for item in trace["firings"]]
        self.assertLess(firings.index("current_service_disruption"), firings.index("critical_service_scope"))
        self.assertEqual(trace["priority"]["rule_id"], "mass_service_outage")

    def test_english_mail_is_critical_with_organization_scope(self):
        prediction = self.rules("Every department is reporting that outgoing emails are being rejected.")
        self.assertEqual((prediction.result.category, prediction.result.priority), ("email", "critical"))

    def test_urgent_word_and_denied_compromise_do_not_escalate(self):
        routine = self.rules("URGENT. Подскажите, как настроить принтер. Работа не страдает.")
        self.assertEqual((routine.result.category, routine.result.priority), ("hardware", "low"))
        denied = self.rules("Нет признаков, что файлы зашифрованы. Фишинг подозреваю, но я не отправил код.")
        self.assertFalse(denied.result.is_critical)
        self.assertFalse(denied.suspected_critical)
        self.assertFalse(denied.result.escalation_required)

    def test_equal_category_signals_leave_an_explicit_conflict(self):
        prediction = self.rules("I have a printer and a browser.")
        self.assertEqual(prediction.result.category, "unknown")
        self.assertEqual(prediction.result.responsible_team, "service_desk")
        self.assertTrue(prediction.result.escalation_required)
        self.assertFalse(prediction.rule_covered)
        self.assertEqual(prediction.trace["category"]["conflicting_candidates"], ["hardware", "software"])

    def llm_decision(self, category, priority, valid=True):
        return make_decision(
            self.taxonomy, category, priority, branch="small_llm", explanation="Тестовое решение.",
            llm_called=True, llm_valid=valid,
        )

    def test_hybrid_threshold_is_inclusive_and_none_disables_bypass(self):
        def unexpected(text):
            self.fail("A known noncritical rule at the threshold bypasses LLM")

        text = "Подскажите, как настроить принтер, работа не страдает."
        rule = self.rules(text)
        hybrid = HybridTriage(self.taxonomy, self.rules, unexpected, rule.result.confidence)
        self.assertEqual(hybrid(text).branch, "hybrid_rules")
        self.assertFalse(hybrid.needs_llm(rule))
        diagnostic = HybridTriage(self.taxonomy, self.rules, unexpected, None)
        self.assertTrue(diagnostic.needs_llm(rule))
        self.assertEqual(hybrid(" ").reason, "empty_input")

    def test_disagreeing_llm_cannot_lower_the_confirmed_critical_priority(self):
        critical = "Антивирус не смог удалить вирус. Файлы зашифрованы, сейчас требуют выкуп."
        llm = self.llm_decision("software", "medium")
        hybrid = HybridTriage(self.taxonomy, self.rules, lambda _: llm, 0.0)
        decision = hybrid(critical)
        self.assertEqual((decision.result.category, decision.result.priority), ("security", "critical"))
        self.assertTrue(decision.llm_called)
        self.assertEqual(decision.reason, "critical_disagreement")
        self.assertTrue(decision.result.escalation_required)

    def test_weak_risk_is_escalated_and_invalid_llm_preserves_known_fields(self):
        suspicion = "После открытия вложения защита зависла. Антивирус не отвечает."
        llm = self.llm_decision("software", "medium")
        hybrid = HybridTriage(self.taxonomy, self.rules, lambda _: llm, 0.0)
        result = hybrid(suspicion)
        self.assertTrue(result.suspected_critical)
        self.assertTrue(result.result.escalation_required)
        self.assertEqual(result.result.priority, "medium")

        text = "Принтер у окна."
        bad = self.llm_decision("unknown", "unknown", valid=False)
        decision = hybrid.combine(self.rules(text), bad)
        self.assertEqual((decision.result.category, decision.result.priority), ("hardware", "unknown"))
        self.assertTrue(decision.result.escalation_required)
        self.assertFalse(decision.llm_valid)
        self.assertEqual(decision.branch, "hybrid_fallback")

    def test_followup_preserves_rule_escalation_after_complete_llm_answer(self):
        text = "I have a printer and a browser."
        original_rule = self.rules(text)
        llm = self.llm_decision("software", "medium")
        legacy = HybridTriage(self.taxonomy, self.rules, lambda _: llm, 0.55)
        followup = HybridTriage(self.taxonomy, self.rules, lambda _: llm, 0.55, preserve_rule_escalation=True)
        legacy_result, fixed = legacy(text), followup(text)
        self.assertTrue(original_rule.result.escalation_required)
        self.assertFalse(legacy_result.result.escalation_required)
        self.assertEqual((fixed.result.category, fixed.result.priority), ("software", "medium"))
        self.assertTrue(fixed.result.escalation_required)
        self.assertFalse(fixed.result.is_critical)
        self.assertEqual(fixed.reason, "rule_escalation_preserved")
        self.assertTrue(fixed.trace["rule_escalation_preserved"])


if __name__ == "__main__":
    unittest.main()
