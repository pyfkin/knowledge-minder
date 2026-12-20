import json
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from typing import Any

import pytest

from app.domain.agent import (
    AgentLimits,
    AgentResult,
    AgentState,
    DecisionKind,
    DispatchStatus,
    JsonObject,
    JsonValue,
    StepEvidence,
    StopReason,
    TokenUsage,
    ToolError,
    ToolResult,
    ToolSafety,
    ToolSpec,
)


def test_nested_json_is_snapshotted_and_canonical():
    nested: list[JsonValue] = [{"z": 1, "a": 2}]
    source: dict[str, JsonValue] = {"nested": nested}
    snapshot = JsonObject.from_mapping(source)
    nested.append(False)
    source.clear()
    assert snapshot.text == '{"nested":[{"a":2,"z":1}]}'
    assert snapshot == JsonObject('{"nested":[{"z":1,"a":2}]}')
    with pytest.raises(FrozenInstanceError):
        snapshot.text = "{}"  # type: ignore[misc]


@pytest.mark.parametrize(
    "raw", ['{"x":{"y":0,"y":1}}', "[]", '{"x":NaN}', '{"x":1e999}', r'{"x":"\ud800"}']
)
def test_invalid_json_objects_are_rejected(raw: str):
    with pytest.raises(ValueError, match="invalid JSON object"):
        JsonObject(raw)


@pytest.mark.parametrize("error", [None, ToolError.UNAVAILABLE])
def test_observation_counts_canonical_utf8_and_escapes(error: ToolError | None):
    fields: dict[str, JsonValue] = {"text": 'é漢"\n'}
    if error is not None:
        fields["error"] = error.value
    base = JsonObject.from_mapping(fields)
    fields["text"] = str(fields["text"]) + "a" * (1024 - len(base.text.encode("utf-8")))
    bound = JsonObject.from_mapping(fields)
    assert len(ToolResult(bound, error).observation.text.encode("utf-8")) == 1024
    fields["text"] = str(fields["text"]) + "a"
    with pytest.raises(ValueError, match="invalid tool observation"):
        ToolResult(JsonObject.from_mapping(fields), error)


def test_limit_and_usage_values():
    assert AgentLimits() == AgentLimits(6, 8192, 180)
    assert TokenUsage(2, 3).total == 5
    with pytest.raises(ValueError):
        AgentLimits(max_steps=True)
    with pytest.raises(ValueError):
        AgentLimits(max_total_tokens=0)
    with pytest.raises(ValueError):
        AgentLimits(timeout_seconds=float("inf"))
    with pytest.raises(ValueError):
        TokenUsage(-1, 0)
    with pytest.raises(ValueError):
        TokenUsage(0, True)


@pytest.mark.parametrize("observation", [{}, {"error": "private"}])
def test_error_code_must_match_observation(observation):
    with pytest.raises(ValueError, match="invalid tool error"):
        ToolResult(JsonObject(json.dumps(observation)), ToolError.UNAVAILABLE)


@pytest.mark.parametrize(
    "number", ["1e-999", "0.10000000000000001", "9007199254740993.0"]
)
def test_lossy_json_numbers_are_rejected(number: str):
    with pytest.raises(ValueError, match="invalid JSON object"):
        JsonObject('{"amount":' + number + "}")


@pytest.mark.parametrize("keyword", ["minimum", "maximum", "multipleOf"])
def test_schema_numeric_constraints_preserve_value_or_are_rejected(keyword: str):
    schema = JsonObject(f'{{"type":"number","{keyword}":0.1}}')
    spec = ToolSpec("read", "Read", schema, ToolSafety.READ_ONLY)
    assert json.loads(spec.parameters.text, parse_float=Decimal)[keyword] == Decimal(
        "0.1"
    )
    with pytest.raises(ValueError, match="invalid JSON object"):
        JsonObject(f'{{"type":"number","{keyword}":0.10000000000000001}}')


@pytest.mark.parametrize("value", ['"tool_unavailable"', '"unknown"', "null", "{}"])
def test_reserved_error_field_requires_classification(value: str):
    with pytest.raises(ValueError, match="invalid tool error"):
        ToolResult(JsonObject('{"error":' + value + "}"))


def _step_evidence() -> StepEvidence:
    return StepEvidence(
        ordinal=1,
        decision=DecisionKind.TOOL_PROPOSAL,
        tool_name="read",
        usage=TokenUsage(2, 1),
        cumulative_known_tokens=3,
        disposition=None,
        dispatch=DispatchStatus.RESULT_RETURNED,
        result_category=ToolError.UNAVAILABLE,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ordinal", 0),
        ("ordinal", -1),
        ("ordinal", True),
        ("ordinal", 1.0),
        ("decision", "tool_proposal"),
        ("decision", []),
        ("tool_name", []),
        ("tool_name", " "),
        ("usage", {"prompt": 2, "completion": 1}),
        ("cumulative_known_tokens", -1),
        ("cumulative_known_tokens", True),
        ("cumulative_known_tokens", 3.0),
        ("cumulative_known_tokens", 2),
        ("disposition", "completed"),
        ("disposition", {}),
        ("dispatch", "result_returned"),
        ("dispatch", []),
        ("result_category", "tool_unavailable"),
        ("result_category", []),
    ],
)
def test_step_evidence_rejects_invalid_constructor_fields(field: str, value: Any):
    with pytest.raises(ValueError, match="invalid step evidence"):
        replace(_step_evidence(), **{field: value})


def test_agent_result_snapshots_evidence_and_rejects_foreign_items():
    evidence: Any = [_step_evidence()]
    result = AgentResult(AgentState("goal"), StopReason.TOOL_FAILED, evidence)
    evidence.clear()
    assert result.evidence == (_step_evidence(),)
    with pytest.raises(FrozenInstanceError):
        result.evidence[0].usage = None  # type: ignore[misc]
    with pytest.raises(ValueError, match="invalid step evidence"):
        AgentResult(AgentState("goal"), StopReason.TOOL_FAILED, [{"ordinal": 1}])  # type: ignore[arg-type]
