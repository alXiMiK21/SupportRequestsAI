"""Common validated output for the five triage systems."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator


Category = Literal["hardware", "software", "network", "access", "email", "security", "unknown"]
Priority = Literal["low", "medium", "high", "critical", "unknown"]
Team = Literal[
    "workplace_support", "application_support", "network_operations", "identity_access",
    "messaging_support", "information_security", "service_desk",
]


class TriageResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    category: Category
    priority: Priority
    responsible_team: Team
    is_critical: bool
    escalation_required: bool
    confidence: Annotated[float, Field(ge=0, le=1)] | None
    explanation: Annotated[str, Field(min_length=1)]

    @model_validator(mode="after")
    def check_route(self, info: ValidationInfo):
        if self.is_critical != (self.priority == "critical"):
            raise ValueError("Criticality must agree with the priority")
        if (self.category == "unknown") != (self.responsible_team == "service_desk"):
            raise ValueError("An unknown category must route to the service desk")
        if (self.is_critical or "unknown" in (self.category, self.priority)) and not self.escalation_required:
            raise ValueError("Criticality or an unknown label requires escalation")
        if info.context:
            taxonomy = info.context["taxonomy"]
            expected_team = taxonomy["team_by_category"].get(self.category, taxonomy["fallback_team"])
            if self.responsible_team != expected_team:
                raise ValueError("The team must agree with the configured routing table")
        return self


@dataclass(frozen=True)
class Decision:
    result: TriageResult
    branch: str
    reason: str | None = None
    rule_covered: bool | None = None
    llm_called: bool = False
    llm_valid: bool | None = None
    suspected_critical: bool = False
    trace: dict = field(default_factory=dict)

    def as_record(self):
        unknown_count = (self.result.category == "unknown") + (self.result.priority == "unknown")
        status = ("classified", "partial_abstention", "abstention")[unknown_count]
        return self.result.model_dump(mode="json") | {
            "status": status,
            "branch": self.branch,
            "reason": self.reason,
            "rule_covered": self.rule_covered,
            "llm_called": self.llm_called,
            "llm_valid": self.llm_valid,
            "suspected_critical": self.suspected_critical,
            "trace": self.trace,
        }


def make_decision(
    taxonomy, category, priority, *, branch, explanation, confidence=None,
    escalation_required=False, reason=None, rule_covered=None, llm_called=False,
    llm_valid=None, suspected_critical=False, trace=None,
) -> Decision:
    critical = priority in taxonomy["critical_priorities"]
    incomplete = category == taxonomy["unknown_category"] or priority == taxonomy["unknown_priority"]
    result = TriageResult.model_validate(
        {
            "category": category,
            "priority": priority,
            "responsible_team": taxonomy["team_by_category"].get(category, taxonomy["fallback_team"]),
            "is_critical": critical,
            "escalation_required": escalation_required or critical or incomplete or suspected_critical,
            "confidence": confidence,
            "explanation": explanation,
        },
        context={"taxonomy": taxonomy},
    )
    return Decision(result, branch, reason, rule_covered, llm_called, llm_valid, suspected_critical, trace or {})
