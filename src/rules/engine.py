"""Declarative lexical facts, forward chaining and deterministic ticket routing."""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from src.schemas.result import Decision, make_decision


# Split adversative clauses as well as sentences so their polarity is independent.
CLAUSES = re.compile(r"[.!?;\n]+|\b(?:но|однако|зато|but|however)\b")


@dataclass(frozen=True)
class FactPattern:
    name: str
    patterns: tuple[re.Pattern[str], ...]
    exclude: tuple[re.Pattern[str], ...]

    @classmethod
    def from_config(cls, name: str, config: dict) -> FactPattern:
        return cls(
            name,
            tuple(re.compile(pattern) for pattern in config["patterns"]),
            tuple(re.compile(pattern) for pattern in config.get("exclude", ())),
        )

    def match(self, clause: str) -> bool:
        return any(pattern.search(clause) for pattern in self.patterns) and not any(
            pattern.search(clause) for pattern in self.exclude
        )


@dataclass(frozen=True)
class Rule:
    name: str
    requires: tuple[str, ...]
    alternatives: tuple[str, ...]
    excludes: tuple[str, ...]
    adds: tuple[str, ...]
    priority: int
    target: str | None
    label: str | None
    confidence: str | None

    @classmethod
    def from_config(cls, config: dict, target: str | None = None) -> Rule:
        return cls(
            config["id"],
            tuple(config.get("all", ())),
            tuple(config.get("any", ())),
            tuple(config.get("none", ())),
            tuple(config.get("add", ())),
            config["rule_priority"],
            target,
            config[target] if target else None,
            config.get("confidence"),
        )

    @property
    def specificity(self) -> int:
        return len(self.requires) + bool(self.alternatives) + len(self.excludes)

    @property
    def rank(self) -> tuple[int, int]:
        return self.priority, self.specificity

    def matches(self, facts: set[str]) -> bool:
        return (
            all(fact in facts for fact in self.requires)
            and (not self.alternatives or any(fact in facts for fact in self.alternatives))
            and all(fact not in facts for fact in self.excludes)
        )

    def premises(self, facts: set[str]) -> list[str]:
        return [*self.requires, *(fact for fact in self.alternatives if fact in facts)]


def ordered(rules: list[Rule]) -> list[Rule]:
    return sorted(rules, key=lambda rule: (-rule.priority, -rule.specificity, rule.name))


class RuleTriage:
    """Extract textual facts, saturate working memory and resolve label conflicts."""

    def __init__(self, taxonomy: dict, config: dict):
        self.taxonomy = taxonomy
        self.patterns = [FactPattern.from_config(name, value) for name, value in config["fact_patterns"].items()]
        self.derivations = ordered([Rule.from_config(item) for item in config["derive_facts"]])
        self.proposals = {
            target: ordered([Rule.from_config(item, target) for item in config[f"{target}_proposals"]])
            for target in ("category", "priority")
        }
        self.confidence = config["confidence_levels"]
        self.suspected_facts = set(config["critical_review"]["suspected_if_any"])
        self.priority_order = {priority: index for index, priority in enumerate(taxonomy["priorities"])}
        self._validate_rules()

    def _validate_rules(self) -> None:
        pattern_names = {pattern.name for pattern in self.patterns}
        fact_names = pattern_names | {fact for rule in self.derivations for fact in rule.adds}
        rules = self.derivations + self.proposals["category"] + self.proposals["priority"]
        if len({rule.name for rule in rules}) != len(rules):
            raise ValueError("Duplicate rule ID")
        for rule in rules:
            listed = set(rule.requires + rule.alternatives + rule.excludes)
            if missing := listed - fact_names:
                raise ValueError(f"Unknown facts in {rule.name}: {sorted(missing)}")
            # Nonmonotonic premises are safe in derivation only against input facts.
            if rule.target is None and set(rule.excludes) - pattern_names:
                raise ValueError(f"Derived exclusions in {rule.name} would make inference order-dependent")
            if rule.target == "category" and rule.label not in self.taxonomy["categories"]:
                raise ValueError(f"Unknown category in {rule.name}: {rule.label}")
            if rule.target == "priority" and rule.label not in self.priority_order:
                raise ValueError(f"Unknown priority in {rule.name}: {rule.label}")
            if rule.target and rule.confidence not in self.confidence:
                raise ValueError(f"Unknown confidence level in {rule.name}: {rule.confidence}")
        if self.suspected_facts - fact_names:
            raise ValueError("Unknown suspected-critical facts")

    def _input_facts(self, text: str) -> dict[str, list[int]]:
        normalized = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").replace("’", "'")
        clauses = [clause for clause in CLAUSES.split(normalized) if clause.strip()]
        evidence = {}
        for pattern in self.patterns:
            matching = [index for index, clause in enumerate(clauses, start=1) if pattern.match(clause)]
            if matching:
                evidence[pattern.name] = matching
        return evidence

    def _derive(self, facts: set[str]) -> list[dict]:
        firings = []
        fired = set()
        while rule := next(
            (rule for rule in self.derivations if rule.name not in fired and rule.matches(facts)),
            None,
        ):
            firings.append({"rule_id": rule.name, "premises": rule.premises(facts), "conclusions": list(rule.adds)})
            facts.update(rule.adds)
            fired.add(rule.name)
        return firings

    def _resolve(self, target: str, facts: set[str]) -> tuple[str, float, dict]:
        candidates = [rule for rule in self.proposals[target] if rule.matches(facts)]
        matching = [rule for rule in candidates if rule.rank == candidates[0].rank] if candidates else []
        labels = {rule.label for rule in matching}
        conflict = len(labels) > 1
        chosen = None
        if matching and not conflict:
            chosen = matching[0]
        elif conflict and target == "priority":
            chosen = max(matching, key=lambda rule: self.priority_order[rule.label])

        label = chosen.label if chosen else self.taxonomy[f"unknown_{target}"]
        confidence = self.confidence[chosen.confidence if chosen else "label_unknown"]
        trace = {
            "selected_label": label,
            "rule_id": chosen.name if chosen else None,
            "conflict": conflict,
            "conflicting_candidates": sorted(labels) if conflict else [],
            "candidates": [
                {
                    "rule_id": rule.name,
                    "label": rule.label,
                    "premises": rule.premises(facts),
                    "rule_priority": rule.priority,
                    "specificity": rule.specificity,
                }
                for rule in candidates
            ],
        }
        return label, confidence, trace

    def __call__(self, text: str) -> Decision:
        evidence = self._input_facts(text)
        facts = set(evidence)
        firings = self._derive(facts)
        category, category_confidence, category_trace = self._resolve("category", facts)
        priority, priority_confidence, priority_trace = self._resolve("priority", facts)
        category_known = category != self.taxonomy["unknown_category"]
        priority_known = priority != self.taxonomy["unknown_priority"]
        suspect_signals = sorted(facts & self.suspected_facts)
        suspected = bool(suspect_signals) and priority not in self.taxonomy["critical_priorities"]
        reason = None
        if category_trace["conflict"]:
            reason = "category_conflict"
        elif not (category_known and priority_known):
            reason = "insufficient_rule_evidence"
        elif suspected:
            reason = "suspected_critical"
        if not text.strip():
            reason = "empty_input"
        category_rule = category_trace["rule_id"] or "вывод отсутствует"
        priority_rule = priority_trace["rule_id"] or "вывод отсутствует"
        return make_decision(
            self.taxonomy, category, priority,
            branch="rules",
            explanation=f"Правила категории: {category_rule}. Правила приоритета: {priority_rule}.",
            confidence=min(category_confidence, priority_confidence),
            escalation_required=suspected or not (category_known and priority_known),
            reason=reason,
            rule_covered=category_known and priority_known,
            suspected_critical=suspected,
            trace={
                "input_facts": evidence,
                "firings": firings,
                "category": category_trace,
                "priority": priority_trace,
                "suspected_critical_signals": suspect_signals,
            },
        )
