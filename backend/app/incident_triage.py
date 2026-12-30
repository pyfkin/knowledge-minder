import asyncio
import json
import logging
import sys
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, nullcontext
from dataclasses import asdict

import httpx2
from anyio import BrokenResourceError, CancelScope, ClosedResourceError

from app.adapters.admission import ProviderSession, production_session
from app.adapters.ollama import make_llm_http_client
from app.adapters.ollama_agent import ExchangeAttemptTimeout, OllamaAgent
from app.adapters.request_execution import (
    RequestExecutionController,
    RequestPolicy,
)
from app.application.agent_runner import AgentRunner
from app.core.config import load_incident_triage_settings, load_trace_settings
from app.core.guardrails import blocks_instruction
from app.core.telemetry import Telemetry, current_span, span
from app.domain.agent import AgentLimits, AgentResult, ProviderFailure, StopReason
from app.domain.documents import require_nonblank, require_valid_text
from app.domain.grounded_answers import AnswerConfigurationInvalid, GroundedAnswerError
from app.mcp_server.client import open_mcp_executor

MAX_GOAL_BYTES = 384
CLEANUP_SECONDS = 5
DEFAULT_LIMITS = AgentLimits()
logger = logging.getLogger(__name__)


class _Resources:
    def __init__(self) -> None:
        self.closing = False
        self.failed = False
        self._cleanup_timer: asyncio.Timeout | None = None
        self._closes: set[asyncio.Task[None]] = set()
        self._late_clients: list[asyncio.Task[None]] = []
        self._active_io: dict[asyncio.Task, CancelScope] = {}

    async def trace_response_close(self, event: str, info: dict[str, object]) -> None:
        # HTTP core can close a failed response inside body iteration.
        if event in (
            "http11.response_closed.failed",
            "http2.response_closed.failed",
        ) and isinstance(info.get("exception"), OSError):
            self.failed = True

    async def run_io[T](
        self,
        operation: Callable[[], Awaitable[T]],
        *,
        timer: asyncio.Timeout | None = None,
    ) -> T:
        scope = CancelScope()

        async def work() -> T:
            with scope:
                try:
                    return await operation()
                except BrokenResourceError, ClosedResourceError:
                    self.failed = True
                    raise
            raise asyncio.CancelledError

        task = asyncio.create_task(work())
        self._active_io[task] = scope
        try:
            async with timer if timer is not None else nullcontext():
                try:
                    result = await asyncio.shield(task)
                except asyncio.CancelledError:
                    # Preserve HTTP core's shielded close. Raw task cancellation
                    # belongs to terminal cleanup grace expiry.
                    scope.cancel()
                    raise
        except TimeoutError:
            if timer is None or not timer.expired():
                self._active_io.pop(task)
                raise
            # The waiter expired. The exchange may still have received a result
            # or failed while cancelling. Join under the workflow deadline and
            # propagate that actual outcome through the adapter's classification.
            await asyncio.wait((task,))
            self._active_io.pop(task)
            if task.cancelled():
                raise ExchangeAttemptTimeout from None
            return task.result()
        except asyncio.CancelledError:
            raise
        except Exception:
            self._active_io.pop(task)
            raise
        self._active_io.pop(task)
        return result

    def start_close(
        self, operation: Callable[[], Awaitable[None]]
    ) -> asyncio.Task[None]:
        task = asyncio.create_task(self._close(operation))
        self._closes.add(task)
        return task

    async def close(self, operation: Callable[[], Awaitable[None]]) -> None:
        task = self.start_close(operation)
        caller = asyncio.current_task()
        if self._cleanup_timer is not None and self._cleanup_timer.expired():
            return
        if not self.closing and caller is not None and caller.cancelling():
            # The runner must leave its work timer before joining the close.
            return
        await asyncio.shield(task)
        self._closes.remove(task)

    async def _close(self, operation: Callable[[], Awaitable[None]]) -> None:
        try:
            await operation()
        except httpx2.HTTPError, OSError, BrokenResourceError, ClosedResourceError:
            self.failed = True

    async def finish_exchange(self) -> bool:
        # run_io has resolved the exchange. Its response close can still be active.
        closes = tuple(self._closes)
        for task in closes:
            await asyncio.shield(task)
            self._closes.remove(task)
        return not self.failed

    async def close_transport(self, operation: Callable[[], Awaitable[None]]) -> None:
        try:
            if self._cleanup_timer is not None and self._cleanup_timer.expired():
                return
            if self._active_io:
                await asyncio.wait(tuple(self._active_io))
            if self._closes:
                await asyncio.wait(tuple(self._closes))
        finally:
            if self._cleanup_timer is not None and self._cleanup_timer.expired():
                await self._interrupt_pending()
                self._late_clients.append(asyncio.create_task(self._close(operation)))
            else:
                await self.close(operation)

    async def _interrupt_pending(self) -> None:
        # An I/O task can register its explicit response close as it exits.
        for tasks in (self._active_io, self._closes):
            pending = [task for task in tasks if not task.done()]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.wait(pending)

    async def finish(self, stack: AsyncExitStack) -> None:
        self.closing = True
        timer = self._cleanup_timer = asyncio.timeout(CLEANUP_SECONDS)
        for scope in self._active_io.values():
            scope.cancel()
        try:
            async with timer:
                await stack.aclose()
                if self._closes:
                    await asyncio.gather(
                        *(asyncio.shield(task) for task in self._closes)
                    )
        except TimeoutError:
            if not timer.expired():
                raise
            self.failed = True
        finally:
            if timer.expired():
                # Grant callbacks registered while unwinding the stack one
                # turn to start before cancelling unfinished cooperative work.
                await asyncio.sleep(0)
            await self._interrupt_pending()
            self._closes.update(self._late_clients)
            self._late_clients.clear()
            await self._interrupt_pending()
            outcomes = await asyncio.gather(*self._active_io, return_exceptions=True)
            self._active_io.clear()
            if self._closes:
                close_outcomes = await asyncio.gather(
                    *self._closes, return_exceptions=True
                )
                self._closes.clear()
            else:
                close_outcomes = []
            if self.failed:
                logger.warning("triage_cleanup_failed")
            for outcome in outcomes:
                if isinstance(outcome, Exception) and not isinstance(
                    outcome,
                    (
                        httpx2.HTTPError,
                        OSError,
                        BrokenResourceError,
                        ClosedResourceError,
                        GroundedAnswerError,
                        ProviderFailure,
                    ),
                ):
                    raise outcome
            for outcome in close_outcomes:
                if isinstance(outcome, Exception):
                    raise outcome


def _project(result: AgentResult) -> dict[str, object]:
    payload: dict[str, object] = {
        "reason": result.reason,
        "evidence": [asdict(step) for step in result.evidence],
    }
    if result.failure is not None:
        payload["failure"] = result.failure
    if result.answer is not None:
        payload["answer"] = result.answer.text
    if result.pending is not None:
        payload["pending"] = {
            "tool_name": result.pending.name,
            "arguments": json.loads(result.pending.arguments.text),
        }
    return payload


def _failure(reason: str) -> dict[str, object]:
    return {"reason": reason, "evidence": []}


async def _run(
    goal: str,
    resources: _Resources,
    limits: AgentLimits,
    provider_transport: httpx2.AsyncBaseTransport | None,
    mcp_transport: httpx2.AsyncBaseTransport | None,
    observe: Callable[[AgentResult, float, float], None] | None = None,
    session: ProviderSession | None = None,
) -> dict[str, object]:
    try:
        llm_settings, mcp_settings = load_incident_triage_settings()
        if session is None:
            session = production_session(load_trace_settings())
    except AnswerConfigurationInvalid:
        return _failure("configuration_failed")

    stack = AsyncExitStack()
    try:
        try:
            provider = make_llm_http_client(llm_settings, transport=provider_transport)
            stack.push_async_callback(resources.close_transport, provider.aclose)
            tools = await stack.enter_async_context(
                open_mcp_executor(
                    mcp_settings,
                    resources.close_transport,
                    transport=mcp_transport,
                    run_io=resources.run_io,
                    start_close=resources.start_close,
                    trace_response_close=resources.trace_response_close,
                )
            )
        except AnswerConfigurationInvalid, httpx2.HTTPError, OSError:
            return _failure("initialization_failed")
        execution = RequestExecutionController(
            RequestPolicy(),
            max_attempts=limits.max_steps,
            session=session,
            output_limit=3072,
            combined_limit=limits.max_total_tokens,
        )
        runner = AgentRunner(
            OllamaAgent(
                llm_settings,
                provider,
                resources.close,
                resources.run_io,
                resources.start_close,
                resources.trace_response_close,
                execution=execution,
                finish_exchange=resources.finish_exchange,
            ),
            tools,
            on_start=execution.attach_deadline,
            has_inference_capacity=execution.has_capacity,
        )
        if observe is not None:
            clock = asyncio.get_running_loop().time
            start = clock()
        result = await runner.run(goal, limits)
        if (
            result.reason == StopReason.BUDGET_EXCEEDED
            and (frame := current_span()) is not None
        ):
            frame.note_recovery("budget_denials")
        if observe is not None:
            try:
                observe(result, start, clock())
            except Exception:  # noqa: BLE001 - Isolate optional observer failures only.
                logger.warning("capture_failed")
    finally:
        await resources.finish(stack)
    if resources.failed and result.reason in (
        StopReason.COMPLETED,
        StopReason.AWAITING_APPROVAL,
    ):
        return {
            "reason": "cleanup_failed",
            "evidence": [asdict(step) for step in result.evidence],
        }
    return _project(result)


async def run_triage(
    raw: bytes,
    *,
    limits: AgentLimits = DEFAULT_LIMITS,
    provider_transport: httpx2.AsyncBaseTransport | None = None,
    mcp_transport: httpx2.AsyncBaseTransport | None = None,
    observe: Callable[[AgentResult, float, float], None] | None = None,
    session: ProviderSession | None = None,
) -> dict[str, object]:
    try:
        if len(raw) > MAX_GOAL_BYTES:
            raise ValueError
        goal = raw.decode("utf-8")
        require_valid_text(goal)
        require_nonblank(goal)
        if blocks_instruction(goal):
            return _failure("invalid_input")
    except ValueError:
        return _failure("invalid_input")

    resources = _Resources()
    owner = asyncio.create_task(
        _run(
            goal, resources, limits, provider_transport, mcp_transport, observe, session
        )
    )
    try:
        return await asyncio.shield(owner)
    except asyncio.CancelledError:
        if not resources.closing:
            owner.cancel()
        while not owner.done():
            try:
                await asyncio.wait((owner,))
            except asyncio.CancelledError:
                continue
        if not owner.cancelled() and owner.exception() is not None:
            logger.warning("triage_cancelled_with_failure")
        raise


def main() -> int:
    telemetry = None
    try:
        try:
            telemetry = Telemetry(load_trace_settings())
            with span("agent.run", telemetry=telemetry, root=True) as trace:
                try:
                    raw = sys.stdin.buffer.read(MAX_GOAL_BYTES + 1)
                except OSError:
                    result = _failure("invalid_input")
                else:
                    result = asyncio.run(run_triage(raw))
                reason = result["reason"]
                if reason == StopReason.COMPLETED:
                    trace.status = "success"
                elif reason == StopReason.AWAITING_APPROVAL:
                    trace.status = "awaiting_approval"
                elif reason == StopReason.DEADLINE_EXCEEDED:
                    trace.status = "timeout"
                elif reason in ("invalid_input", StopReason.INVALID_PROPOSAL):
                    trace.status = "rejected"
                else:
                    trace.status = "failed"
        except AnswerConfigurationInvalid:
            result = _failure("configuration_failed")
        print(json.dumps(result, ensure_ascii=True, separators=(",", ":")), flush=True)
    except KeyboardInterrupt:
        return 130
    finally:
        if telemetry is not None:
            telemetry.close()
    return (
        0
        if result["reason"] in (StopReason.COMPLETED, StopReason.AWAITING_APPROVAL)
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
