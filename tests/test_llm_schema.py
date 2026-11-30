from pathlib import Path

import pytest
from pydantic import ValidationError
import yaml

from src.llm.classifier import ContextLimit, SmallLLMTriage, decode_labels, json_prefix_tokens
from src.schemas.result import TriageResult, make_decision


ROOT = Path(__file__).resolve().parents[1]
TAXONOMY = yaml.safe_load((ROOT / "configs/data.yaml").read_text(encoding="utf-8"))["taxonomy"]


@pytest.mark.parametrize("response", [
    '```json\n{"category":"network","priority":"high"}\n```',
    '{"category":"network","category":"email","priority":"high"}',
    '{"category":"payments","priority":"high"}',
    '{"category":"network","priority":"high","department":"network_operations"}',
    '{"category":"network","priority":1}',
    '{"category":"network"}',
])
def test_schema_rejects_malformed_model_responses(response):
    with pytest.raises((ValidationError, ValueError)):
        decode_labels(response)
    system = SmallLLMTriage(TAXONOMY, {"prompt_version": "technical"}, lambda text: response)
    result = system("Проверка")
    assert result.llm_called and not result.llm_valid
    assert result.result.responsible_team == "service_desk"
    assert result.result.escalation_required


def test_critical_and_partial_llm_predictions_keep_their_labels():
    system = SmallLLMTriage(TAXONOMY, {"prompt_version": "technical"},
                           lambda text: '{"category":"unknown","priority":"critical"}')
    decision = system("У сервиса серьёзный сбой.")
    assert decision.llm_valid
    assert decision.result.category == "unknown"
    assert decision.result.priority == "critical"
    assert decision.result.escalation_required and decision.result.is_critical
    assert decision.result.confidence is None


def test_context_budget_refuses_without_a_model_call():
    def exceeds_budget(text):
        raise ContextLimit

    system = SmallLLMTriage(TAXONOMY, {"prompt_version": "technical"}, exceeds_budget)
    decision = system("Обращение")
    assert not decision.llm_called and decision.llm_valid is None
    assert decision.reason == "context_limit"
    assert decision.result.escalation_required


def test_mismatched_route_fails_common_schema():
    decision = make_decision(TAXONOMY, "network", "high", branch="technical", explanation="Проверка")
    fields = decision.result.model_dump()
    fields["responsible_team"] = "identity_access"
    with pytest.raises(ValidationError):
        TriageResult.model_validate(fields, context={"taxonomy": TAXONOMY})


def test_decoding_grammar_allows_only_label_paths():
    class CharacterTokenizer:
        @staticmethod
        def encode(text, add_special_tokens=False):
            return [ord(character) for character in text]

    eos = 0
    allowed = json_prefix_tokens(CharacterTokenizer(), TAXONOMY, eos, 64)
    stack = [()]
    completed = set()
    while stack:
        prefix = stack.pop()
        for token in allowed[prefix]:
            if token == eos:
                labels = decode_labels("".join(map(chr, prefix)))
                completed.add((labels.category, labels.priority))
            else:
                stack.append((*prefix, token))
    assert len(completed) == 35
    assert ("network", "critical") in completed
    assert ("unknown", "unknown") in completed
