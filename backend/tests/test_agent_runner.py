import asyncio
from collections.abc import Awaitable, Callable
from typing import cast

import pytest

from app.application.agent_runner import AgentRunner
from app.domain.agent import (
    AgentLimits,
    AgentState,
    AgentStep,
    CompletedTurn,
    DecisionResponse,
    DispatchStatus,
    FailureCode,
    FinalAnswer,
    JsonObject,
    ProviderFailure,
    StopReason,
    TokenUsage,
    ToolError,
    ToolFailure,
    ToolProposal,
    ToolResult,
    ToolSafety,
    ToolSpec,
)

GOAL = "synthetic goal"
SCHEMA = JsonObject('{"type":"object"}')
READ = ToolSpec("read", "Read an incident", SCHEMA, ToolSafety.READ_ONLY)
WRITE = ToolSpec("write", "Propose a change", SCHEMA, ToolSafety.DESTRUCTIVE)
OBSERVATION = ToolResult(JsonObject('{"text":"private observation"}'))
ANSWER = FinalAnswer("private final answer")


def proposal(raw: str = "{}", name: str = "read") -> ToolProposal:
    return ToolProposal(name, JsonObject(raw))


def response(decision: FinalAnswer | ToolProposal, tokens: int = 2) -> DecisionResponse:
    return DecisionResponse(decision, TokenUsage(tokens - 1, 1))


class FakeLLMAdapter:
    def __init__(self, *script: DecisionResponse | Exception) -> None:
        self.script = list(script)
        self.calls: list[tuple[tuple[CompletedTurn, ...], int]] = []
        self.wait: Callable[[], Awaitable[None]] | None = None

    async def decide(
        self,
        goal: str,
        completed_turns: tuple[CompletedTurn, ...],
        tool_specs: tuple[ToolSpec, ...],
        remaining_reported_tokens: int,
    ) -> DecisionResponse:
        assert goal == GOAL
        assert type(tool_specs) is tuple
        self.calls.append((completed_turns, remaining_reported_tokens))
        if self.wait is not None:
            await self.wait()
        next_item = self.script.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class FakeToolExecutor:
    def __init__(self, result: ToolResult | Exception = OBSERVATION) -> None:
        self.specs = (READ, WRITE)
        self.calls: list[tuple[str, JsonObject]] = []
        self.valid = True
        self.discoveries = 0
        self.result = result
        self.discover_wait: Callable[[], Awaitable[None]] | None = None
        self.execute_wait: Callable[[], Awaitable[None]] | None = None

    async def list_tools(self) -> tuple[ToolSpec, ...]:
        self.discoveries += 1
        if self.discover_wait is not None:
            await self.discover_wait()
        return self.specs

    def validate_arguments(self, tool_spec: ToolSpec, arguments: JsonObject) -> bool:
        assert tool_spec in self.specs
        return self.valid

    async def execute(self, tool_name: str, arguments: JsonObject) -> ToolResult:
        self.calls.append((tool_name, arguments))
        if self.execute_wait is not None:
            await self.execute_wait()
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_completes_with_correlated_observation_and_safe_evidence():
    call = proposal('{"text":"private argument"}')
    llm = FakeLLMAdapter(response(call), response(ANSWER))
    tools = FakeToolExecutor()
    result = asyncio.run(AgentRunner(llm, tools).run(GOAL, AgentLimits(2, 4)))
    assert result.reason is StopReason.COMPLETED
    assert result.answer == ANSWER
    assert tools.calls == [(call.name, call.arguments)]
    assert tools.discoveries == 1
    assert llm.calls == [((), 4), ((CompletedTurn(1, call, OBSERVATION),), 2)]
    assert result.state.step_count == 2 and result.state.total_tokens == 4
    assert result.evidence[0].dispatch is DispatchStatus.RESULT_RETURNED
    assert result.evidence[1].cumulative_known_tokens == 4
    assert "private" not in repr(result.evidence)
    mutable = list(result.state.history)
    copied = AgentState(GOAL, cast(tuple[AgentStep, ...], mutable))
    mutable.clear()
    assert copied == result.state


@pytest.mark.parametrize(
    ("decision", "budget", "reason"),
    [
        (proposal(), 3, StopReason.MAX_STEPS_REACHED),
        (proposal(), 2, StopReason.BUDGET_EXCEEDED),
        (proposal(), 1, StopReason.BUDGET_EXCEEDED),
        (ANSWER, 3, StopReason.COMPLETED),
        (ANSWER, 2, StopReason.COMPLETED),
        (ANSWER, 1, StopReason.BUDGET_EXCEEDED),
        (proposal(name="write"), 3, StopReason.AWAITING_APPROVAL),
        (proposal(name="write"), 2, StopReason.AWAITING_APPROVAL),
        (proposal(name="write"), 1, StopReason.BUDGET_EXCEEDED),
    ],
)
def test_last_step_budget_and_hitl_precedence(decision, budget, reason):
    llm = FakeLLMAdapter(response(decision))
    tools = FakeToolExecutor()
    result = asyncio.run(AgentRunner(llm, tools).run(GOAL, AgentLimits(1, budget)))
    assert result.reason is reason
    assert result.pending == (
        decision if reason is StopReason.AWAITING_APPROVAL else None
    )
    assert result.answer == (decision if reason is StopReason.COMPLETED else None)
    assert len(llm.calls) == 1 and tools.calls == []
    assert result.state.total_tokens == 2
    assert result.evidence[0].dispatch is DispatchStatus.NOT_DISPATCHED


@pytest.mark.parametrize(
    ("steps", "budget", "reason"),
    [
        (3, 5, StopReason.LOOP_DETECTED),
        (2, 5, StopReason.MAX_STEPS_REACHED),
        (2, 4, StopReason.BUDGET_EXCEEDED),
    ],
)
def test_consecutive_canonical_repeat_and_guard_order(steps, budget, reason):
    call = proposal('{"nested":{"a":1,"b":2}}')
    same = proposal('{"nested":{"b":2,"a":1}}')
    tools = FakeToolExecutor(
        ToolResult(JsonObject('{"error":"tool_unavailable"}'), ToolError.UNAVAILABLE)
    )
    llm = FakeLLMAdapter(response(call), response(same))
    result = asyncio.run(AgentRunner(llm, tools).run(GOAL, AgentLimits(steps, budget)))
    assert result.reason is reason
    assert tools.calls == [(call.name, call.arguments)]
    assert len(llm.calls) == 2
    assert result.evidence[0].result_category is ToolError.UNAVAILABLE


@pytest.mark.parametrize(
    ("first", "different"), [('{"a":[1,2]}', '{"a":[2,1]}'), ('{"a":1}', '{"a":1.0}')]
)
def test_nonconsecutive_and_different_arguments_are_allowed(first, different):
    calls = (proposal(first), proposal(different), proposal(first))
    llm = FakeLLMAdapter(*(response(call) for call in calls), response(ANSWER))
    tools = FakeToolExecutor()
    result = asyncio.run(AgentRunner(llm, tools).run(GOAL, AgentLimits(4)))
    assert result.reason is StopReason.COMPLETED
    assert tools.calls == [(call.name, call.arguments) for call in calls]


@pytest.mark.parametrize("name", ["unknown private input", "write"])
def test_invalid_proposal_stops_before_hitl(name):
    tools = FakeToolExecutor()
    tools.valid = False
    llm = FakeLLMAdapter(response(proposal(name=name)))
    result = asyncio.run(AgentRunner(llm, tools).run(GOAL))
    assert result.reason is StopReason.INVALID_PROPOSAL
    assert result.failure is (
        FailureCode.INVALID_ARGUMENTS if name == "write" else FailureCode.UNKNOWN_TOOL
    )
    assert result.pending is None and tools.calls == []
    assert "private" not in repr(result.evidence)


def test_empty_catalog_allows_final_and_duplicate_catalog_stops_before_inference():
    tools = FakeToolExecutor()
    tools.specs = ()
    llm = FakeLLMAdapter(response(ANSWER))
    runner = AgentRunner(llm, tools)
    assert asyncio.run(runner.run(GOAL)).reason is StopReason.COMPLETED
    tools.specs = (READ, READ)
    result = asyncio.run(runner.run(GOAL))
    assert result.failure is FailureCode.CATALOG
    assert result.state.step_count == 0 and len(llm.calls) == 1


@pytest.mark.parametrize(
    ("failure", "reason", "known"),
    [
        (ProviderFailure(), StopReason.PROVIDER_FAILED, 2),
        (ProviderFailure(TokenUsage(1, 2)), StopReason.PROVIDER_FAILED, 5),
        (ProviderFailure(TokenUsage(2, 2)), StopReason.BUDGET_EXCEEDED, 6),
        (TimeoutError("private"), StopReason.PROVIDER_FAILED, 2),
        (cast(DecisionResponse, object()), StopReason.PROVIDER_FAILED, 2),
    ],
)
def test_failed_inference_accounts_only_known_usage(failure, reason, known):
    llm = FakeLLMAdapter(response(proposal()), failure)
    tools = FakeToolExecutor()
    result = asyncio.run(AgentRunner(llm, tools).run(GOAL, AgentLimits(3, 5)))
    assert result.reason is reason
    assert result.state.step_count == 2 and result.state.total_tokens == known
    assert (result.evidence[-1].usage is None) == (known == 2)
    assert len(tools.calls) == 1


@pytest.mark.parametrize(
    "invalid",
    [ToolFailure("private"), TimeoutError("private"), cast(ToolResult, object())],
)
def test_executor_failure_has_unknown_outcome_and_stops(invalid):
    llm = FakeLLMAdapter(response(proposal()))
    tools = FakeToolExecutor(invalid)
    result = asyncio.run(AgentRunner(llm, tools).run(GOAL))
    assert result.reason is StopReason.TOOL_FAILED
    assert len(tools.calls) == len(llm.calls) == 1
    assert result.evidence[0].dispatch is DispatchStatus.OUTCOME_UNKNOWN
    assert result.evidence[0].result_category is None


def test_reserved_error_without_classification_cannot_reach_runner_evidence():
    class MalformedExecutor(FakeToolExecutor):
        async def execute(self, tool_name: str, arguments: JsonObject) -> ToolResult:
            await super().execute(tool_name, arguments)
            try:
                return ToolResult(JsonObject('{"error":"tool_unavailable"}'))
            except ValueError:
                raise ToolFailure("invalid result") from None

    tools = MalformedExecutor()
    llm = FakeLLMAdapter(response(proposal()), response(ANSWER))
    result = asyncio.run(AgentRunner(llm, tools).run(GOAL))
    assert result.reason is StopReason.TOOL_FAILED
    assert result.evidence[0].dispatch is DispatchStatus.OUTCOME_UNKNOWN
    assert result.evidence[0].result_category is None
    assert len(llm.calls) == len(tools.calls) == 1


def test_equivalent_fractional_proposals_loop_after_one_dispatch():
    llm = FakeLLMAdapter(
        response(proposal('{"amount":0.10}')), response(proposal('{"amount":1e-1}'))
    )
    tools = FakeToolExecutor()
    result = asyncio.run(AgentRunner(llm, tools).run(GOAL))
    assert result.reason is StopReason.LOOP_DETECTED
    assert tools.calls == [("read", JsonObject('{"amount":0.1}'))]


def test_lossy_provider_argument_cannot_alias_previous_tool_proposal():
    class LossyLLM(FakeLLMAdapter):
        async def decide(
            self, goal, completed_turns, tool_specs, remaining_reported_tokens
        ):
            decision = await super().decide(
                goal, completed_turns, tool_specs, remaining_reported_tokens
            )
            if completed_turns:
                try:
                    return response(proposal('{"amount":0.10000000000000001}'))
                except ValueError:
                    raise ProviderFailure(decision.usage) from None
            return decision

    llm = LossyLLM(response(proposal('{"amount":0.1}')), response(ANSWER))
    tools = FakeToolExecutor()
    result = asyncio.run(AgentRunner(llm, tools).run(GOAL))
    assert result.reason is StopReason.PROVIDER_FAILED
    assert result.state.total_tokens == 4
    assert tools.calls == [("read", JsonObject('{"amount":0.1}'))]


@pytest.mark.parametrize("can_trim", [False, True])
def test_fake_executor_observation_bound_policy(can_trim):
    oversized = "private oversized " * 200

    class OversizedExecutor(FakeToolExecutor):
        async def execute(self, tool_name: str, arguments: JsonObject) -> ToolResult:
            await super().execute(tool_name, arguments)
            if can_trim:
                marker = "[truncated]"
                overhead = len(JsonObject.from_mapping({"text": marker}).text.encode())
                return ToolResult(
                    JsonObject.from_mapping(
                        {"text": oversized[: 1024 - overhead] + marker}
                    )
                )
            return ToolResult(
                JsonObject('{"error":"observation_too_large"}'),
                ToolError.OBSERVATION_TOO_LARGE,
            )

    llm = FakeLLMAdapter(response(proposal()), response(ANSWER))
    tools = OversizedExecutor()
    result = asyncio.run(AgentRunner(llm, tools).run(GOAL))
    assert result.reason is StopReason.COMPLETED and len(tools.calls) == 1
    observed = llm.calls[-1][0][0].result
    if can_trim:
        assert len(observed.observation.text.encode()) == 1024
        assert "[truncated]" in observed.observation.text
    else:
        assert observed.observation.text == '{"error":"observation_too_large"}'
    assert oversized not in repr(result.state) + repr(result.evidence)
    assert result.evidence[0].result_category == (observed.error or "success")


@pytest.mark.parametrize("phase", ["discovery", "inference", "execution"])
@pytest.mark.parametrize("external", [False, True])
def test_interruption_unwinds_active_port(phase, external):
    async def scenario() -> None:
        entered = asyncio.Event()
        released = asyncio.Event()

        async def block() -> None:
            try:
                entered.set()
                await asyncio.Future()
            finally:
                released.set()

        llm = FakeLLMAdapter(response(proposal()))
        tools = FakeToolExecutor()
        if phase == "discovery":
            tools.discover_wait = block
        elif phase == "inference":
            llm.wait = block
        else:
            tools.execute_wait = block

        async with asyncio.timeout(5):
            limits = AgentLimits(timeout_seconds=2 if external else 0.1)
            task = asyncio.create_task(AgentRunner(llm, tools).run(GOAL, limits))
            await entered.wait()
            if external:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                result = await task
                assert result.reason is StopReason.DEADLINE_EXCEEDED
                assert result.state.step_count == (0 if phase == "discovery" else 1)
                if phase == "inference":
                    assert result.evidence[0].usage is None
                if phase == "execution":
                    assert result.evidence[0].dispatch is DispatchStatus.OUTCOME_UNKNOWN
                    assert result.state.total_tokens == 2
            assert released.is_set()
            assert len(tools.calls) == (1 if phase == "execution" else 0)
            assert len(llm.calls) == (0 if phase == "discovery" else 1)
            assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())


def test_blank_goal_and_unexpected_programming_error():
    tools = FakeToolExecutor()
    llm = FakeLLMAdapter(RuntimeError("bug"))
    runner = AgentRunner(llm, tools)
    with pytest.raises(ValueError):
        asyncio.run(runner.run(" "))
    assert tools.discoveries == 0
    with pytest.raises(RuntimeError, match="bug"):
        asyncio.run(runner.run(GOAL))
