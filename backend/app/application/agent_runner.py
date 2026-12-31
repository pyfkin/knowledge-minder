"""Sequential agent execution through the domain ports."""

import asyncio
from collections.abc import Callable
from dataclasses import replace

from app.domain.agent import (
    AgentLimits,
    AgentResult,
    AgentState,
    AgentStep,
    CompletedTurn,
    DecisionKind,
    DecisionResponse,
    DispatchStatus,
    FailureCode,
    FinalAnswer,
    LLMPort,
    ProviderAdmissionRejected,
    ProviderFailure,
    StepEvidence,
    StopReason,
    ToolExecutorPort,
    ToolFailure,
    ToolProposal,
    ToolResult,
    ToolSafety,
    ToolSpec,
)

DEFAULT_LIMITS = AgentLimits()


class _Stop(Exception):
    def __init__(self, reason: StopReason, failure: FailureCode | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.failure = failure


class AgentRunner:
    def __init__(
        self,
        llm: LLMPort,
        tools: ToolExecutorPort,
        *,
        on_start: Callable[[float], None] | None = None,
        has_inference_capacity: Callable[[], bool] | None = None,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._on_start = on_start
        self._has_inference_capacity = has_inference_capacity

    async def run(self, goal: str, limits: AgentLimits = DEFAULT_LIMITS) -> AgentResult:
        initial = AgentState(goal)
        if type(limits) is not AgentLimits:
            raise ValueError("invalid agent limits")
        clock = asyncio.get_running_loop().time
        deadline = clock() + limits.timeout_seconds
        steps: list[AgentStep] = []
        catalog: dict[str, ToolSpec] = {}

        def check_deadline() -> None:
            if clock() >= deadline:
                raise _Stop(StopReason.DEADLINE_EXCEEDED)

        timeout = asyncio.timeout_at(deadline)
        try:
            async with timeout:
                check_deadline()
                if self._on_start is not None:
                    self._on_start(deadline)
                specs = await self._discover()
                check_deadline()
                catalog.update((spec.name, spec) for spec in specs)
                await self._run_steps(
                    initial.goal, limits, catalog, steps, check_deadline
                )
        except TimeoutError:
            if not timeout.expired():
                raise
            stop = _Stop(StopReason.DEADLINE_EXCEEDED)
        except _Stop as exc:
            stop = _Stop(StopReason.DEADLINE_EXCEEDED) if clock() >= deadline else exc
        else:
            raise RuntimeError("agent loop ended without a stop reason")

        # A stop between decisions must preserve the preceding step's outcome.
        if steps and steps[-1].result is None:
            steps[-1] = replace(steps[-1], disposition=stop.reason)
        decision = steps[-1].decision if steps else None
        return AgentResult(
            state=AgentState(goal, tuple(steps)),
            reason=stop.reason,
            evidence=_project(steps, catalog),
            answer=decision
            if stop.reason is StopReason.COMPLETED and isinstance(decision, FinalAnswer)
            else None,
            pending=decision
            if stop.reason is StopReason.AWAITING_APPROVAL
            and isinstance(decision, ToolProposal)
            else None,
            failure=stop.failure,
        )

    async def _discover(self) -> tuple[ToolSpec, ...]:
        try:
            specs = await self._tools.list_tools()
        except ToolFailure, TimeoutError:
            raise _Stop(StopReason.TOOL_FAILED, FailureCode.CATALOG) from None
        if (
            type(specs) is not tuple
            or any(type(spec) is not ToolSpec for spec in specs)
            or len({spec.name for spec in specs}) != len(specs)
        ):
            raise _Stop(StopReason.TOOL_FAILED, FailureCode.CATALOG)
        return specs

    async def _run_steps(
        self,
        goal: str,
        limits: AgentLimits,
        catalog: dict[str, ToolSpec],
        steps: list[AgentStep],
        check_deadline: Callable[[], None],
    ) -> None:
        turns: list[CompletedTurn] = []
        specs = tuple(catalog.values())
        total = 0

        while True:
            check_deadline()
            if total >= limits.max_total_tokens:
                raise _Stop(StopReason.BUDGET_EXCEEDED)
            if len(steps) >= limits.max_steps:
                raise _Stop(StopReason.MAX_STEPS_REACHED)

            steps.append(AgentStep(len(steps) + 1))
            try:
                response = await self._llm.decide(
                    goal, tuple(turns), specs, limits.max_total_tokens - total
                )
            except ProviderFailure as exc:
                steps[-1] = replace(steps[-1], usage=exc.usage)
                if isinstance(exc, ProviderAdmissionRejected) or (
                    exc.usage is not None
                    and total + exc.usage.total > limits.max_total_tokens
                ):
                    raise _Stop(StopReason.BUDGET_EXCEEDED) from None
                raise _Stop(StopReason.PROVIDER_FAILED, FailureCode.PROVIDER) from None
            except TimeoutError:
                raise _Stop(StopReason.PROVIDER_FAILED, FailureCode.PROVIDER) from None
            if type(response) is not DecisionResponse:
                raise _Stop(StopReason.PROVIDER_FAILED, FailureCode.INVALID_RESPONSE)

            proposal = response.decision
            total += response.usage.total
            steps[-1] = replace(steps[-1], decision=proposal, usage=response.usage)
            check_deadline()
            if total > limits.max_total_tokens:
                raise _Stop(StopReason.BUDGET_EXCEEDED)
            if isinstance(proposal, FinalAnswer):
                raise _Stop(StopReason.COMPLETED)

            spec = catalog.get(proposal.name)
            if spec is None:
                raise _Stop(StopReason.INVALID_PROPOSAL, FailureCode.UNKNOWN_TOOL)
            self._validate(spec, proposal)
            check_deadline()
            if spec.safety is ToolSafety.DESTRUCTIVE:
                raise _Stop(StopReason.AWAITING_APPROVAL)
            if total == limits.max_total_tokens:
                raise _Stop(StopReason.BUDGET_EXCEEDED)
            if len(steps) == limits.max_steps:
                raise _Stop(StopReason.MAX_STEPS_REACHED)
            if turns and turns[-1].proposal == proposal:
                raise _Stop(StopReason.LOOP_DETECTED)

            check_deadline()
            if (
                self._has_inference_capacity is not None
                and not self._has_inference_capacity()
            ):
                raise _Stop(StopReason.BUDGET_EXCEEDED)
            steps[-1] = replace(steps[-1], dispatch=DispatchStatus.OUTCOME_UNKNOWN)
            result = await self._execute(proposal)
            steps[-1] = replace(
                steps[-1], dispatch=DispatchStatus.RESULT_RETURNED, result=result
            )
            check_deadline()
            turns.append(CompletedTurn(len(steps), proposal, result))

    def _validate(self, spec: ToolSpec, proposal: ToolProposal) -> None:
        try:
            valid = self._tools.validate_arguments(spec, proposal.arguments)
        except ToolFailure, TimeoutError:
            raise _Stop(StopReason.TOOL_FAILED, FailureCode.TOOL) from None
        if type(valid) is not bool:
            raise _Stop(StopReason.TOOL_FAILED, FailureCode.TOOL)
        if not valid:
            raise _Stop(StopReason.INVALID_PROPOSAL, FailureCode.INVALID_ARGUMENTS)

    async def _execute(self, proposal: ToolProposal) -> ToolResult:
        try:
            result = await self._tools.execute(proposal.name, proposal.arguments)
        except ToolFailure, TimeoutError:
            raise _Stop(StopReason.TOOL_FAILED, FailureCode.TOOL) from None
        if type(result) is not ToolResult:
            raise _Stop(StopReason.TOOL_FAILED, FailureCode.INVALID_RESULT)
        return result


def _project(
    steps: list[AgentStep], catalog: dict[str, ToolSpec]
) -> tuple[StepEvidence, ...]:
    evidence: list[StepEvidence] = []
    total = 0
    for step in steps:
        kind = None
        name = None
        if isinstance(step.decision, FinalAnswer):
            kind = DecisionKind.FINAL_ANSWER
        elif isinstance(step.decision, ToolProposal):
            kind = DecisionKind.TOOL_PROPOSAL
            if step.decision.name in catalog:
                name = step.decision.name
        if step.usage is not None:
            total += step.usage.total
        evidence.append(
            StepEvidence(
                ordinal=step.ordinal,
                decision=kind,
                tool_name=name,
                usage=step.usage,
                cumulative_known_tokens=total,
                disposition=step.disposition,
                dispatch=step.dispatch,
                result_category=(step.result.error or "success")
                if step.result is not None
                else None,
            )
        )
    return tuple(evidence)
