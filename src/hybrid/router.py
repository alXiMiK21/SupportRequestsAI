"""Threshold routing and critical-case escalation for hybrid triage."""

from __future__ import annotations

from typing import Callable

from src.schemas.result import Decision, make_decision


class HybridTriage:
    """Combine independent predictions, preserving the rule trace for review."""

    def __init__(
        self,
        taxonomy: dict,
        rules: Callable[[str], Decision],
        llm: Callable[[str], Decision],
        threshold: float | None,
        *,
        preserve_rule_escalation: bool = False,
    ):
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1 or None to disable bypass")
        self.taxonomy = taxonomy
        self.rules = rules
        self.llm = llm
        self.threshold = threshold
        self.preserve_rule_escalation = preserve_rule_escalation

    def needs_llm(self, rule: Decision) -> bool:
        if rule.reason == "empty_input":
            return False
        result = rule.result
        bypass = (
            self.threshold is not None
            and rule.rule_covered is True
            and not result.escalation_required
            and not result.is_critical
            and not rule.suspected_critical
            and result.confidence is not None
            and result.confidence >= self.threshold
        )
        return not bypass

    def combine(self, rule: Decision, llm: Decision | None) -> Decision:
        ours = rule.result
        metadata = {
            "rule_covered": rule.rule_covered,
            "suspected_critical": rule.suspected_critical or bool(llm and llm.suspected_critical),
            "trace": {"threshold": self.threshold, "rules": rule.trace, "llm": llm.trace if llm else None},
        }
        if not self.needs_llm(rule):
            metadata["suspected_critical"] = rule.suspected_critical
            metadata["trace"]["llm"] = None
            return make_decision(
                self.taxonomy, ours.category, ours.priority,
                branch="hybrid_rules",
                explanation=ours.explanation,
                confidence=ours.confidence,
                escalation_required=ours.escalation_required,
                reason=rule.reason,
                **metadata,
            )

        llm_metadata = {
            "llm_called": bool(llm and llm.llm_called),
            "llm_valid": llm.llm_valid if llm else None,
        }
        if llm is None or llm.llm_valid is not True:
            return make_decision(
                self.taxonomy, ours.category, ours.priority,
                branch="hybrid_fallback",
                explanation="LLM не дала валидного ответа. Сохранён вывод правил, требуется проверка оператором.",
                confidence=ours.confidence,
                escalation_required=True,
                reason=(llm.reason or "invalid_llm_response") if llm else "llm_unavailable",
                **metadata, **llm_metadata,
            )

        theirs = llm.result
        unknown_category = self.taxonomy["unknown_category"]
        unknown_priority = self.taxonomy["unknown_priority"]
        category = theirs.category if theirs.category != unknown_category else ours.category
        priority = theirs.priority if theirs.priority != unknown_priority else ours.priority
        if ours.is_critical:
            category = ours.category if ours.category != unknown_category else theirs.category
            priority = ours.priority
            return make_decision(
                self.taxonomy, category, priority,
                branch="hybrid_critical",
                explanation="Подтверждён критичный сигнал правил. Обращение требуется проверить оператору.",
                confidence=ours.confidence if category == ours.category else None,
                escalation_required=True,
                reason="critical_review" if theirs.is_critical else "critical_disagreement",
                **metadata, **llm_metadata,
            )

        partial = theirs.category == unknown_category or theirs.priority == unknown_priority
        kept_rule_escalation = self.preserve_rule_escalation and ours.escalation_required
        escalation = metadata["suspected_critical"] or partial or theirs.escalation_required
        explanation = (
            "Вывод LLM проверен. Для неопределённых полей сохранены доступные оценки правил."
            if partial else "Метка выбрана по валидированному ответу малой LLM."
        )
        reason = None
        if metadata["suspected_critical"]:
            reason = "suspected_critical"
        elif theirs.is_critical:
            reason = "critical_review"
        elif partial:
            reason = "partial_llm_response"
        if self.preserve_rule_escalation:
            metadata["trace"]["rule_escalation_preserved"] = kept_rule_escalation
        if kept_rule_escalation and not escalation:
            reason = "rule_escalation_preserved"
            explanation += " Сохранена передача оператору по результату правил."
        return make_decision(
            self.taxonomy, category, priority,
            branch="hybrid_llm",
            explanation=explanation,
            confidence=None,
            escalation_required=escalation or kept_rule_escalation,
            reason=reason,
            **metadata, **llm_metadata,
        )

    def __call__(self, text: str) -> Decision:
        rule = self.rules(text)
        llm = self.llm(text) if self.needs_llm(rule) else None
        return self.combine(rule, llm)
