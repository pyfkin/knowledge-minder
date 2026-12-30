"""Provider-independent contracts for a bounded agent run."""

import json
import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Literal, Protocol

MAX_OBSERVATION_BYTES = 1024

type JsonValue = (
    None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]
)


def _unique_pairs(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _parse_preserved_float(token: str) -> float:
    value = float(token)
    # Compare decimal values at the JSON boundary, including underflow to zero.
    # Finite floats serialize with Python's shortest round-tripping decimal.
    try:
        if math.isfinite(value) and Decimal(token) == Decimal(repr(value)):
            return value
    except InvalidOperation:
        pass
    raise ValueError("JSON number cannot be preserved")


def _validate_json(value: object) -> None:
    if type(value) in (str, int, bool) or value is None:
        return
    if isinstance(value, float) and math.isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            _validate_json(item)
        return
    if isinstance(value, dict) and all(type(key) is str for key in value):
        for item in value.values():
            _validate_json(item)
        return
    raise ValueError("invalid JSON value")


@dataclass(frozen=True, slots=True)
class JsonObject:
    text: str

    def __post_init__(self) -> None:
        if type(self.text) is not str:
            raise ValueError("expected JSON text")
        try:
            value = json.loads(
                self.text,
                object_pairs_hook=_unique_pairs,
                parse_float=_parse_preserved_float,
            )
            if not isinstance(value, dict):
                raise TypeError("expected JSON object")
            _validate_json(value)
            canonical = json.dumps(
                value,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            canonical.encode("utf-8")
        except TypeError, ValueError, RecursionError:
            raise ValueError("invalid JSON object") from None
        object.__setattr__(self, "text", canonical)

    @classmethod
    def from_mapping(cls, value: dict[str, JsonValue]) -> JsonObject:
        try:
            _validate_json(value)
            return cls(json.dumps(value, allow_nan=False))
        except ValueError, RecursionError:
            raise ValueError("invalid JSON object") from None


def _nonblank(value: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError("expected nonblank text")


@dataclass(frozen=True, slots=True)
class AgentLimits:
    max_steps: int = 6
    max_total_tokens: int = 8192
    timeout_seconds: float = 180

    def __post_init__(self) -> None:
        for count in (self.max_steps, self.max_total_tokens):
            if type(count) is not int or count <= 0:
                raise ValueError("expected positive integer limit")
        if (
            type(self.timeout_seconds) not in (int, float)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("expected positive finite timeout")


class ToolSafety(StrEnum):
    READ_ONLY = "read_only"
    DESTRUCTIVE = "destructive"


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: JsonObject
    safety: ToolSafety

    def __post_init__(self) -> None:
        _nonblank(self.name)
        _nonblank(self.description)
        if (
            type(self.parameters) is not JsonObject
            or type(self.safety) is not ToolSafety
        ):
            raise ValueError("invalid tool spec")


@dataclass(frozen=True, slots=True)
class FinalAnswer:
    text: str

    def __post_init__(self) -> None:
        _nonblank(self.text)


@dataclass(frozen=True, slots=True)
class ToolProposal:
    name: str
    arguments: JsonObject

    def __post_init__(self) -> None:
        _nonblank(self.name)
        if type(self.arguments) is not JsonObject:
            raise ValueError("invalid tool arguments")


@dataclass(frozen=True, slots=True)
class TokenUsage:
    prompt: int
    completion: int

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 0 for n in (self.prompt, self.completion)):
            raise ValueError("invalid token usage")

    @property
    def total(self) -> int:
        return self.prompt + self.completion


@dataclass(frozen=True, slots=True)
class DecisionResponse:
    decision: FinalAnswer | ToolProposal
    usage: TokenUsage

    def __post_init__(self) -> None:
        if (
            type(self.decision) not in (FinalAnswer, ToolProposal)
            or type(self.usage) is not TokenUsage
        ):
            raise ValueError("invalid decision response")


class ProviderFailure(Exception):
    """Expected provider failure, optionally with validated usage."""

    def __init__(self, usage: TokenUsage | None = None) -> None:
        if usage is not None and type(usage) is not TokenUsage:
            raise ValueError("invalid token usage")
        super().__init__("provider_failed")
        self.usage = usage


class ProviderAdmissionRejected(ProviderFailure):
    """The workflow budget prevented a provider attempt."""


class ToolFailure(Exception):
    """Expected failure to discover, validate or execute a tool."""


class ToolError(StrEnum):
    INVALID_ARGUMENTS = "invalid_arguments"
    UNAVAILABLE = "tool_unavailable"
    OBSERVATION_TOO_LARGE = "observation_too_large"


@dataclass(frozen=True, slots=True)
class ToolResult:
    observation: JsonObject
    error: ToolError | None = None

    def __post_init__(self) -> None:
        if (
            type(self.observation) is not JsonObject
            or len(self.observation.text.encode("utf-8")) > MAX_OBSERVATION_BYTES
        ):
            raise ValueError("invalid tool observation")
        observation = json.loads(self.observation.text)
        if self.error is None:
            if "error" in observation:
                raise ValueError("invalid tool error observation")
        elif (
            type(self.error) is not ToolError or observation.get("error") != self.error
        ):
            raise ValueError("invalid tool error observation")


@dataclass(frozen=True, slots=True)
class CompletedTurn:
    step: int
    proposal: ToolProposal
    result: ToolResult

    def __post_init__(self) -> None:
        if (
            type(self.step) is not int
            or self.step <= 0
            or type(self.proposal) is not ToolProposal
            or type(self.result) is not ToolResult
        ):
            raise ValueError("invalid completed turn")


class StopReason(StrEnum):
    COMPLETED = "completed"
    MAX_STEPS_REACHED = "max_steps_reached"
    BUDGET_EXCEEDED = "budget_exceeded"
    LOOP_DETECTED = "loop_detected"
    AWAITING_APPROVAL = "awaiting_approval"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    INVALID_PROPOSAL = "invalid_proposal"
    PROVIDER_FAILED = "provider_failed"
    TOOL_FAILED = "tool_failed"


class FailureCode(StrEnum):
    CATALOG = "invalid_or_unavailable_catalog"
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_ARGUMENTS = "invalid_arguments"
    PROVIDER = "provider_failed"
    INVALID_RESPONSE = "invalid_decision_response"
    TOOL = "tool_failed"
    INVALID_RESULT = "invalid_tool_result"


class DispatchStatus(StrEnum):
    NOT_DISPATCHED = "not_dispatched"
    OUTCOME_UNKNOWN = "outcome_unknown"
    RESULT_RETURNED = "result_returned"


class DecisionKind(StrEnum):
    FINAL_ANSWER = "final_answer"
    TOOL_PROPOSAL = "tool_proposal"


@dataclass(frozen=True, slots=True)
class AgentStep:
    ordinal: int
    decision: FinalAnswer | ToolProposal | None = None
    usage: TokenUsage | None = None
    disposition: StopReason | None = None
    dispatch: DispatchStatus = DispatchStatus.NOT_DISPATCHED
    result: ToolResult | None = None

    def __post_init__(self) -> None:
        if (
            type(self.ordinal) is not int
            or self.ordinal <= 0
            or (
                self.decision is not None
                and type(self.decision) not in (FinalAnswer, ToolProposal)
            )
            or (self.usage is not None and type(self.usage) is not TokenUsage)
            or (
                self.disposition is not None
                and type(self.disposition) is not StopReason
            )
            or type(self.dispatch) is not DispatchStatus
            or (self.result is not None and type(self.result) is not ToolResult)
        ):
            raise ValueError("invalid agent step")
        if (self.result is not None) != (
            self.dispatch is DispatchStatus.RESULT_RETURNED
        ):
            raise ValueError("inconsistent dispatch result")
        if (
            self.dispatch is not DispatchStatus.NOT_DISPATCHED
            and type(self.decision) is not ToolProposal
        ):
            raise ValueError("dispatch requires a tool proposal")


@dataclass(frozen=True, slots=True)
class AgentState:
    goal: str
    history: tuple[AgentStep, ...] = ()

    def __post_init__(self) -> None:
        _nonblank(self.goal)
        history = tuple(self.history)
        if any(type(step) is not AgentStep for step in history):
            raise ValueError("invalid agent history")
        object.__setattr__(self, "history", history)

    @property
    def step_count(self) -> int:
        return len(self.history)

    @property
    def total_tokens(self) -> int:
        return sum(step.usage.total for step in self.history if step.usage is not None)


@dataclass(frozen=True, slots=True)
class StepEvidence:
    ordinal: int
    decision: DecisionKind | None
    tool_name: str | None
    usage: TokenUsage | None
    cumulative_known_tokens: int
    disposition: StopReason | None
    dispatch: DispatchStatus
    result_category: Literal["success"] | ToolError | None

    def __post_init__(self) -> None:
        if (
            type(self.ordinal) is not int
            or self.ordinal <= 0
            or (self.decision is not None and type(self.decision) is not DecisionKind)
            or (
                self.tool_name is not None
                and (type(self.tool_name) is not str or not self.tool_name.strip())
            )
            or (self.usage is not None and type(self.usage) is not TokenUsage)
            or type(self.cumulative_known_tokens) is not int
            or self.cumulative_known_tokens < 0
            or (
                self.usage is not None
                and self.cumulative_known_tokens < self.usage.total
            )
            or (
                self.disposition is not None
                and type(self.disposition) is not StopReason
            )
            or type(self.dispatch) is not DispatchStatus
            or (
                self.result_category is not None
                and type(self.result_category) is not ToolError
                and not (
                    type(self.result_category) is str
                    and self.result_category == "success"
                )
            )
        ):
            raise ValueError("invalid step evidence")


@dataclass(frozen=True, slots=True)
class AgentResult:
    state: AgentState
    reason: StopReason
    evidence: tuple[StepEvidence, ...]
    answer: FinalAnswer | None = None
    pending: ToolProposal | None = None
    failure: FailureCode | None = None

    def __post_init__(self) -> None:
        if (
            type(self.state) is not AgentState
            or type(self.reason) is not StopReason
            or (self.answer is not None and type(self.answer) is not FinalAnswer)
            or (self.pending is not None and type(self.pending) is not ToolProposal)
            or (self.failure is not None and type(self.failure) is not FailureCode)
        ):
            raise ValueError("invalid agent result")
        if (self.answer is not None) != (self.reason is StopReason.COMPLETED):
            raise ValueError("inconsistent final answer")
        if (self.pending is not None) != (self.reason is StopReason.AWAITING_APPROVAL):
            raise ValueError("inconsistent pending proposal")
        evidence = tuple(self.evidence)
        if any(type(item) is not StepEvidence for item in evidence):
            raise ValueError("invalid step evidence")
        object.__setattr__(self, "evidence", evidence)


class LLMPort(Protocol):
    async def decide(
        self,
        goal: str,
        completed_turns: tuple[CompletedTurn, ...],
        tool_specs: tuple[ToolSpec, ...],
        remaining_reported_tokens: int,
    ) -> DecisionResponse: ...


class ToolExecutorPort(Protocol):
    async def list_tools(self) -> tuple[ToolSpec, ...]: ...

    def validate_arguments(
        self, tool_spec: ToolSpec, arguments: JsonObject
    ) -> bool: ...

    async def execute(self, tool_name: str, arguments: JsonObject) -> ToolResult: ...
