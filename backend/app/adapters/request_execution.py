import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from random import SystemRandom

from app.adapters.admission import (
    Charge,
    ExchangeOutcome,
    ProviderSession,
    Route,
    checked_usage,
    current_provider_session,
)
from app.core.telemetry import current_span
from app.domain.grounded_answers import (
    AnswerDeadlineExceeded,
    AnswerInputTooLarge,
    ProviderBudgetExceeded,
    ProviderProtocolError,
    ProviderRequestFailed,
)


@dataclass(frozen=True)
class RequestPolicy:
    timeout_seconds: int = 180
    connect_timeout: float = 3
    read_timeout: float = 90
    write_timeout: float = 5
    pool_timeout: float = 2
    transport_backoffs: tuple[float, ...] = (0.5, 1)
    max_retry_after: int = 5
    max_response_bytes: int = 65_536
    max_output_tokens: int = 768
    max_question_bytes: int = 384
    max_excerpts: int = 3
    max_excerpt_bytes: int = 1024
    max_total_excerpt_bytes: int = 1536


_DAY = r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)"
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
_TIME = r"[0-9]{2}:[0-9]{2}:[0-9]{2}"
_HTTP_DATE = re.compile(
    rf"{_DAY}, [0-9]{{2}} {_MONTH} [0-9]{{4}} {_TIME} GMT"
    rf"|(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), "
    rf"[0-9]{{2}}-{_MONTH}-[0-9]{{2}} {_TIME} GMT"
    rf"|{_DAY} {_MONTH} [ 0-9][0-9] {_TIME} [0-9]{{4}}"
)


def utc_now() -> datetime:
    return datetime.now(UTC)


_MAX_RETRY_JITTER = 1.5


def retry_jitter() -> float:
    return SystemRandom().uniform(0.5, _MAX_RETRY_JITTER)


def secondary_model(model: str, workflow: str, enabled: bool) -> str | None:
    if enabled and workflow == "rag" and model == "qwen3:4b-instruct":
        return "qwen3:8b-q4_K_M"
    if enabled and workflow == "agent" and model == "qwen3:8b-q4_K_M":
        return "qwen3:4b-instruct"
    return None


class TransientChatFailure(Exception):
    """Only raised once the transport owner has confirmed safe local cleanup."""

    def __init__(
        self, retry_after: str | None = None, *, timeout: bool = False
    ) -> None:
        super().__init__("chat_timeout" if timeout else "chat_transient")
        self.retry_after = retry_after
        self.timeout = timeout


class ProviderCapViolation(ProviderProtocolError):
    def __init__(self, prompt: int | None, completion: int | None) -> None:
        super().__init__("provider_cap_violation")
        self.prompt = prompt
        self.completion = completion


@dataclass(frozen=True, slots=True)
class ChatAttempt:
    body: bytes
    model: str
    fallback_used: bool
    timeout: float
    estimated_input_tokens: int
    start: Callable[[], None]
    observe: Callable[[object], None]


@dataclass(frozen=True, slots=True)
class _Candidate:
    route: Route
    body: bytes
    charge: Charge


class RequestExecutionController:
    def __init__(
        self,
        policy: RequestPolicy,
        *,
        max_attempts: int,
        outstanding: int = 0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now: Callable[[], datetime] = utc_now,
        jitter: Callable[[], float] = retry_jitter,
        session: ProviderSession | None = None,
        output_limit: int = 3072,
        planning_output_limit: int | None = None,
        combined_limit: int | None = None,
    ) -> None:
        if type(outstanding) is not int or not 0 <= outstanding <= max_attempts:
            raise ValueError("invalid_reservation")
        self.outstanding = outstanding
        self.policy = policy
        self.max_attempts = max_attempts
        self.attempts = 0
        self.transport_retries = 0
        self._validation_retried = False
        self._deadline: float | None = None
        self._timer: asyncio.Timeout | None = None
        self._attached = False
        self._stopped = False
        self._sleep = sleep
        self._now = now
        self._jitter = jitter
        self._session = session or current_provider_session() or ProviderSession()
        self._output_limit = output_limit
        self._planning_output_limit = planning_output_limit
        self._combined_limit = combined_limit
        self._charged = Charge()
        self._fallback: str | None = None
        self.last_chat: ChatAttempt | None = None
        self._canonical_primary = False

    async def run[T](
        self,
        operation: Callable[[], Awaitable[T]],
        *,
        on_start: Callable[[float], None] | None = None,
    ) -> T:
        if self._deadline is not None:
            raise ProviderBudgetExceeded("workflow_already_started")
        self._deadline = asyncio.get_running_loop().time() + self.policy.timeout_seconds
        timeout = asyncio.timeout_at(self._deadline)
        try:
            async with timeout:
                self._timer = timeout
                if on_start is not None:
                    on_start(self._deadline)
                result = await operation()
                self.remaining()
                return result
        except TimeoutError:
            if timeout.expired():
                raise AnswerDeadlineExceeded("deadline_expired") from None
            raise
        except ProviderBudgetExceeded:
            self._note("budget_denials")
            raise
        finally:
            self._timer = None

    def stop_for_cleanup(self) -> None:
        """The owner cancels the task and bounds cleanup separately."""
        if self._timer is None or self._stopped:
            return
        self._stopped = True
        if not self._timer.expired():
            self._timer.reschedule(None)

    def attach_deadline(self, deadline: float) -> None:
        """Use an already-active AgentRunner deadline without creating another timer."""
        if self._deadline is not None:
            raise ProviderBudgetExceeded("workflow_already_started")
        self._deadline = deadline
        self._attached = True

    def remaining(self) -> float:
        if self._deadline is None or (self._timer is None and not self._attached):
            raise ProviderBudgetExceeded("inactive_workflow")
        if self._stopped:
            raise asyncio.CancelledError
        if self._timer is not None and self._timer.expired():
            raise AnswerDeadlineExceeded("deadline_expired")
        remaining = self._deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise AnswerDeadlineExceeded("deadline_expired")
        return remaining

    def enable_planning(self) -> None:
        self.remaining()
        if self.attempts or self.max_attempts != 4:
            raise ProviderBudgetExceeded("invalid_planning_transition")
        self.max_attempts = 5
        if self._planning_output_limit is not None:
            self._output_limit = self._planning_output_limit

    def has_capacity(self) -> bool:
        return self.attempts < self.max_attempts

    def require_generation_capacity(self, *, local: bool) -> None:
        """Reject known-impossible generation before a V1 source read."""
        self._session.require_generation_capacity(local=local)

    def _check_attempt(self, *, first: bool = False) -> None:
        self.remaining()
        if self.max_attempts - self.attempts <= (0 if first else self.outstanding):
            raise ProviderBudgetExceeded("attempts_exhausted")

    def reserve_attempt(self, *, first: bool = True) -> None:
        self._check_attempt(first=first)
        if first and self.outstanding:
            self.outstanding -= 1
        self.attempts += 1

    def allow_validation_retry(self) -> bool:
        self.remaining()
        if self._validation_retried:
            return False
        self._check_attempt()
        self._validation_retried = True
        return True

    async def retry_transport(self, retry_after: str | None = None) -> None:
        await self._wait_retry(self._retry_delay(retry_after))

    async def _wait_retry(self, delay: float) -> None:
        if delay >= self.remaining():
            raise AnswerDeadlineExceeded("retry_exceeds_deadline")
        self.transport_retries += 1
        await self._sleep(delay)

    def _retry_delay(self, retry_after: str | None) -> float:
        remaining = self.remaining()
        indicated = self._retry_after_seconds(retry_after)
        if indicated > self.policy.max_retry_after:
            raise ProviderRequestFailed("rate_limited")
        if self.transport_retries >= len(self.policy.transport_backoffs):
            raise ProviderRequestFailed("transport_retries_exhausted")
        self._check_attempt()
        delay = max(
            self.policy.transport_backoffs[self.transport_retries] * self._jitter(),
            indicated,
        )
        if delay >= remaining:
            raise AnswerDeadlineExceeded("retry_exceeds_deadline")
        return delay

    def _candidate(
        self,
        route: Route,
        body: bytes,
        *,
        local: bool,
        max_request_bytes: int,
        extra: Charge | None = None,
    ) -> _Candidate:
        fields = json.loads(body)
        ceiling = fields["max_tokens"]
        debit = extra or Charge()
        request = self._charged + debit
        rolling = self._session.availability(extra_entry=extra is not None) - debit
        hold_final = int(route[2] == "planning")
        cap = min(
            ceiling,
            self._output_limit - request.output - hold_final,
            rolling.output - hold_final,
        )
        if cap <= 0:
            raise ProviderBudgetExceeded("output_budget_exhausted")
        while True:
            if fields["model"] == route[1] and cap == ceiling:
                rendered = body
            else:
                rendered = json.dumps(
                    {**fields, "model": route[1], "max_tokens": cap},
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode()
            # The Agent shares input and output capacity. Exhaust one decimal
            # width at a time so a shorter cap can free combined capacity.
            narrower = (
                0 if self._combined_limit is None else 10 ** (len(str(cap)) - 1) - 1
            )
            if len(rendered) > max_request_bytes:
                if not narrower:
                    raise AnswerInputTooLarge("request_bytes_exceeded")
            else:
                cost = self._session.cost_for(route, rendered, local=local)
                estimated_input = self._session.input_for(route, rendered)
                if estimated_input <= min(
                    self._session.max_input_tokens - request.input, rolling.input
                ) and cost <= min(
                    self._session.max_request_cost - request.cost, rolling.cost
                ):
                    combined = (
                        cap
                        if self._combined_limit is None
                        else self._combined_limit
                        - request.input
                        - request.output
                        - estimated_input
                    )
                    if combined >= cap:
                        return _Candidate(
                            route, rendered, Charge(estimated_input, cap, cost)
                        )
                    if combined > narrower:
                        cap = combined
                        continue
                    if not narrower:
                        raise ProviderBudgetExceeded("output_budget_exhausted")
                elif not narrower:
                    raise ProviderBudgetExceeded("token_or_cost_budget_exhausted")
            cap = narrower

    def _pick_recovery(
        self,
        *,
        primary: Route,
        secondary: Route,
        body: bytes,
        local: bool,
        max_request_bytes: int,
        delay: float,
        attempt_timeout: float,
    ) -> bool:
        if not self._session.available_route(secondary):
            return False
        try:
            self._candidate(
                secondary, body, local=local, max_request_bytes=max_request_bytes
            )
        except ProviderBudgetExceeded, AnswerInputTooLarge:
            return False
        if (
            not self._session.available_route(primary)
            or self.max_attempts - self.attempts - self.outstanding < 2
            or len(self.policy.transport_backoffs) - self.transport_retries < 2
        ):
            return True
        next_delay = (
            self.policy.transport_backoffs[self.transport_retries + 1]
            * _MAX_RETRY_JITTER
        )
        if self.remaining() - delay <= 2 * attempt_timeout + next_delay:
            return True
        try:
            next_primary = self._candidate(
                primary, body, local=local, max_request_bytes=max_request_bytes
            )
            self._candidate(
                secondary,
                body,
                local=local,
                max_request_bytes=max_request_bytes,
                extra=next_primary.charge,
            )
        except ProviderBudgetExceeded, AnswerInputTooLarge:
            return True
        return False

    async def chat(
        self,
        *,
        destination: str,
        model: str,
        secondary: str | None,
        capability: str,
        body: bytes,
        local: bool,
        exchange: Callable[[ChatAttempt], Awaitable[object]],
        protocol_usable: Callable[[object], bool],
        first: bool = True,
        max_request_bytes: int,
        attempt_timeout: float = 75,
    ) -> object:
        route: Route = (destination, self._fallback or model, capability)
        alternative = (
            None if secondary is None else (destination, secondary, capability)
        )
        recovering = False
        self._canonical_primary = True
        while True:
            self._check_attempt(first=first)
            if not self._session.available_route(route):
                self._note("circuit_skips")
                if (
                    alternative is None
                    or route == alternative
                    or self._fallback is not None
                ):
                    raise ProviderRequestFailed(
                        "transport_retries_exhausted" if recovering else "circuit_open"
                    )
                route = alternative
            try:
                candidate = self._candidate(
                    route, body, local=local, max_request_bytes=max_request_bytes
                )
                result = await self._chat_exchange(
                    candidate,
                    model,
                    exchange,
                    protocol_usable,
                    first=first,
                    attempt_timeout=attempt_timeout,
                    original_body=body,
                )
            except TransientChatFailure as exc:
                recovering = True
                first = False
                delay = self._retry_delay(exc.retry_after)
                if (
                    alternative is not None
                    and self._fallback is None
                    and self._pick_recovery(
                        primary=route,
                        secondary=alternative,
                        body=body,
                        local=local,
                        max_request_bytes=max_request_bytes,
                        delay=delay,
                        attempt_timeout=attempt_timeout,
                    )
                ):
                    route = alternative
                # Check that a generation can still be afforded before backing off.
                self._candidate(
                    route, body, local=local, max_request_bytes=max_request_bytes
                )
                await self._wait_retry(delay)
            else:
                return result

    async def _chat_exchange(
        self,
        candidate: _Candidate,
        primary: str,
        exchange: Callable[[ChatAttempt], Awaitable[object]],
        protocol_usable: Callable[[object], bool],
        *,
        first: bool,
        attempt_timeout: float,
        original_body: bytes,
    ) -> object:
        lease = self._session.enter_route(candidate.route)
        if lease is None:
            self._note("circuit_skips")
            raise ProviderRequestFailed("circuit_open")
        outcome: ExchangeOutcome = "unsent"
        started = False
        task = asyncio.current_task()
        cancellations = task.cancelling() if task is not None else 0
        try:
            entry = self._session.reserve(candidate.charge)
            self._charged += candidate.charge

            def start() -> None:
                nonlocal started, outcome
                if started:
                    raise RuntimeError("chat_attempt_already_started")
                if task is not None and task.cancelling() > cancellations:
                    raise asyncio.CancelledError
                self._session.confirm_send(entry)
                self.reserve_attempt(first=first)
                started = True
                outcome = "interrupted"
                self._canonical_primary &= candidate.body == original_body
                if candidate.route[1] != primary:
                    self._fallback = candidate.route[1]

            def observe(envelope: object) -> None:
                if not started:
                    raise RuntimeError("chat_attempt_not_started")
                if entry.settled:
                    return
                prompt, completion = checked_usage(envelope)
                frame = current_span()
                if frame is not None and frame.name == "llm.generation":
                    frame.reported_input_for_estimate = prompt
                charge = replace(
                    candidate.charge,
                    input=prompt if prompt is not None else candidate.charge.input,
                    output=completion
                    if completion is not None
                    else candidate.charge.output,
                )
                self._session.settle(entry, charge)
                self._charged += charge - candidate.charge
                if charge.output > candidate.charge.output:
                    self._session.disable_route(lease)
                    raise ProviderCapViolation(prompt, completion)

            try:
                attempt = ChatAttempt(
                    candidate.body,
                    candidate.route[1],
                    candidate.route[1] != primary,
                    min(self.remaining(), attempt_timeout),
                    candidate.charge.input,
                    start,
                    observe,
                )
                envelope = await exchange(attempt)
                observe(envelope)
            except TransientChatFailure:
                if task is not None and task.cancelling() > cancellations:
                    raise asyncio.CancelledError from None
                outcome = "transient" if started else "unsent"
                raise
            except ProviderRequestFailed, ProviderProtocolError:
                if task is not None and task.cancelling() > cancellations:
                    raise asyncio.CancelledError from None
                outcome = "terminal" if started else "unsent"
                self.remaining()
                raise
            finally:
                if not started:
                    self._session.settle(entry, Charge(), unsent=True)
                    self._charged -= candidate.charge
            if task is not None and task.cancelling() > cancellations:
                raise asyncio.CancelledError
            self.remaining()
            outcome = "usable" if protocol_usable(envelope) else "terminal"
            self.last_chat = attempt
            return envelope
        finally:
            probe = self._session.finish_route(lease, outcome)
            if probe is not None and (frame := current_span()) is not None:
                frame.note_probe(probe)

    @staticmethod
    def _note(name: str) -> None:
        frame = current_span()
        if frame is not None:
            frame.note_recovery(name)

    def canonical_primary(self, attempt: ChatAttempt, body: bytes) -> bool:
        return (
            self._canonical_primary
            and not attempt.fallback_used
            and attempt.body == body
        )

    def _retry_after_seconds(self, value: str | None) -> float:
        if value is None:
            return 0
        value = value.strip()
        if value.isascii() and value.isdecimal():
            digits = value.lstrip("0") or "0"
            if len(digits) > len(str(self.policy.max_retry_after)):
                return self.policy.max_retry_after + 1
            return int(digits)
        if not _HTTP_DATE.fullmatch(value):
            return 0
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=UTC)
            return max(0, (date - self._now()).total_seconds())
        except ValueError, OverflowError:
            return 0
