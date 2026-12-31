import asyncio
import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Literal

import pytest

from app.adapters.admission import ProviderSession
from app.adapters.request_execution import (
    ChatAttempt,
    RequestExecutionController,
    RequestPolicy,
    TransientChatFailure,
)
from app.domain.grounded_answers import (
    AnswerDeadlineExceeded,
    ProviderBudgetExceeded,
    ProviderProtocolError,
    ProviderRequestFailed,
)


@pytest.mark.parametrize("cap", [4, 5])
def test_attempt_caps_and_single_active_workflow(cap: Literal[4, 5]) -> None:
    controller = RequestExecutionController(RequestPolicy(), max_attempts=cap)

    async def run() -> None:
        for _ in range(cap):
            controller.reserve_attempt()
        with pytest.raises(ProviderBudgetExceeded, match="attempts_exhausted"):
            controller.reserve_attempt()

    with pytest.raises(ProviderBudgetExceeded, match="inactive_workflow"):
        controller.reserve_attempt()
    asyncio.run(controller.run(run))
    assert controller.attempts == cap
    with pytest.raises(ProviderBudgetExceeded, match="workflow_already_started"):
        asyncio.run(controller.run(run))


@pytest.mark.parametrize(
    ("retry_after", "first"),
    [
        (None, 0.5),
        ("bad", 0.5),
        ("Thu, 01 Jan 2026 00:00:04 XYZ", 0.5),
        ("Thu, 01 Jan 2026 00:00:04 GMT junk", 0.5),
        ("Thursday, 01-Jan-26 00:00:04 GMT", 4),
        ("Thu Jan  1 00:00:04 2026", 4),
        ("0", 0.5),
        ("3", 3),
        ("Thu, 01 Jan 2026 00:00:04 GMT", 4),
        ("Wed, 31 Dec 2025 23:59:59 GMT", 0.5),
    ],
)
def test_shared_backoff_and_retry_after(retry_after: str | None, first: float) -> None:
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    controller = RequestExecutionController(
        RequestPolicy(),
        max_attempts=4,
        sleep=sleep,
        now=lambda: datetime(2026, 1, 1, tzinfo=UTC),
        jitter=lambda: 1.0,
    )

    async def run() -> None:
        controller.reserve_attempt()
        await controller.retry_transport(retry_after)
        controller.reserve_attempt()
        await controller.retry_transport()
        controller.reserve_attempt()
        with pytest.raises(ProviderRequestFailed, match="transport_retries_exhausted"):
            await controller.retry_transport()

    asyncio.run(controller.run(run))
    assert delays == [first, 1]


@pytest.mark.parametrize(
    ("delay", "reason"), [("6", "rate_limited"), ("2", "retry_exceeds_deadline")]
)
def test_retry_delay_can_prevent_retry(delay: str, reason: str) -> None:
    async def sleep(_delay: float) -> None:
        pytest.fail("must not sleep")

    controller = RequestExecutionController(
        RequestPolicy(timeout_seconds=1), max_attempts=4, sleep=sleep
    )
    error = ProviderRequestFailed if delay == "6" else AnswerDeadlineExceeded
    with pytest.raises(error, match=reason):
        asyncio.run(controller.run(lambda: controller.retry_transport(delay)))
    assert controller.transport_retries == 0


def test_independent_timeout_is_preserved() -> None:
    async def run() -> None:
        raise TimeoutError("independent")

    controller = RequestExecutionController(RequestPolicy(), max_attempts=4)
    with pytest.raises(TimeoutError, match="independent"):
        asyncio.run(controller.run(run))


@pytest.mark.parametrize("already_sent", [True, False])
def test_planning_transition(already_sent: bool) -> None:
    controller = RequestExecutionController(RequestPolicy(), max_attempts=4)
    with pytest.raises(ProviderBudgetExceeded):
        controller.enable_planning()

    async def run() -> None:
        before = controller.remaining()
        if already_sent:
            controller.reserve_attempt()
        else:
            controller.enable_planning()
        with pytest.raises(ProviderBudgetExceeded):
            controller.enable_planning()
        assert controller.max_attempts == (4 if already_sent else 5)
        assert controller.remaining() <= before

    asyncio.run(controller.run(run))
    with pytest.raises(ProviderBudgetExceeded):
        controller.enable_planning()


async def send_chat(
    controller: RequestExecutionController,
    exchange: Callable[[ChatAttempt], Awaitable[object]],
    *,
    secondary: str | None = None,
) -> object:
    return await controller.chat(
        destination="http://127.0.0.1:11434/v1",
        model="synthetic",
        secondary=secondary,
        capability="structured",
        body=b'{"model":"synthetic","max_tokens":768}',
        local=True,
        exchange=exchange,
        protocol_usable=lambda _: True,
        max_request_bytes=4096,
    )


@pytest.mark.parametrize(
    ("input_evidence", "priced", "max_input", "max_cost", "rolling_cost", "reason"),
    [
        (None, True, 2, 2, 2, "input_estimate_unavailable"),
        (2, False, 2, 2, 2, "unpriced_provider"),
        (2, True, 2, 1, 2, "token_or_cost_budget_exhausted"),
        (2, True, 2, 2, 1, "token_or_cost_budget_exhausted"),
        (2, True, 1, 2, 2, "token_or_cost_budget_exhausted"),
    ],
)
def test_chat_admission_rejects_before_exchange(
    input_evidence: int | None,
    priced: bool,
    max_input: int,
    max_cost: int,
    rolling_cost: int,
    reason: str,
) -> None:
    controller = RequestExecutionController(
        RequestPolicy(),
        max_attempts=4,
        session=ProviderSession(
            input_estimate=lambda *_: input_evidence,
            cost_bound=lambda *_: 2 if priced else None,
            max_input_tokens=max_input,
            rolling_input_tokens=10,
            rolling_output_tokens=4096,
            max_request_cost=max_cost,
            rolling_cost=rolling_cost,
        ),
    )

    async def exchange(_attempt: ChatAttempt) -> object:
        pytest.fail("budget rejection must precede the exchange")

    with pytest.raises(ProviderBudgetExceeded, match=reason):
        asyncio.run(controller.run(lambda: send_chat(controller, exchange)))
    assert controller.attempts == 0


def test_unknown_usage_retains_full_allowance_and_prevents_third_send() -> None:
    delays: list[float] = []
    caps: list[int] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    controller = RequestExecutionController(
        RequestPolicy(),
        max_attempts=4,
        sleep=sleep,
        jitter=lambda: {0: 0.5, 1: 1.5}[len(delays)],
        output_limit=1536,
        session=ProviderSession(
            input_estimate=lambda *_: 2,
            local_no_billing=True,
            max_input_tokens=10,
            rolling_input_tokens=10,
            rolling_output_tokens=4096,
        ),
    )

    async def exchange(attempt: ChatAttempt) -> object:
        attempt.start()
        caps.append(json.loads(attempt.body)["max_tokens"])
        raise TransientChatFailure(timeout=True)

    with pytest.raises(ProviderBudgetExceeded, match="output_budget_exhausted"):
        asyncio.run(controller.run(lambda: send_chat(controller, exchange)))
    assert caps == [768, 768]
    assert delays == [0.25]
    assert (controller.attempts, controller.transport_retries) == (2, 1)


def test_cap_contradiction_disables_route_for_subsequent_workflows() -> None:
    session = ProviderSession(
        input_estimate=lambda *_: 2,
        local_no_billing=True,
        max_input_tokens=10,
        rolling_input_tokens=100,
        rolling_output_tokens=4096,
    )
    attempts: list[ChatAttempt] = []

    async def exchange(attempt: ChatAttempt) -> object:
        attempt.start()
        attempts.append(attempt)
        return {"usage": {"prompt_tokens": 2, "completion_tokens": 769}}

    first = RequestExecutionController(RequestPolicy(), max_attempts=4, session=session)
    with pytest.raises(ProviderProtocolError, match="provider_cap_violation"):
        asyncio.run(first.run(lambda: send_chat(first, exchange)))

    second = RequestExecutionController(
        RequestPolicy(), max_attempts=4, session=session
    )
    with pytest.raises(ProviderRequestFailed, match="circuit_open"):
        asyncio.run(second.run(lambda: send_chat(second, exchange)))
    assert len(attempts) == first.attempts == 1
    assert second.attempts == 0
    assert session.availability().output == 4096 - 769


@pytest.mark.parametrize("reported_input", [1, None])
def test_input_settlement_releases_only_attributable_unused_estimate(
    reported_input: int | None,
) -> None:
    session = ProviderSession(
        input_estimate=lambda *_: 4,
        local_no_billing=True,
        max_input_tokens=6,
        rolling_input_tokens=6,
        rolling_output_tokens=4096,
    )
    controller = RequestExecutionController(
        RequestPolicy(), max_attempts=4, session=session
    )

    async def exchange(attempt: ChatAttempt) -> object:
        attempt.start()
        assert attempt.estimated_input_tokens == 4
        return {"usage": {"prompt_tokens": reported_input, "completion_tokens": 1}}

    async def run() -> None:
        await send_chat(controller, exchange)
        if reported_input is None:
            assert session.availability().input == 2
            with pytest.raises(
                ProviderBudgetExceeded, match="token_or_cost_budget_exhausted"
            ):
                await send_chat(controller, exchange)
        else:
            assert session.availability().input == 5
            await send_chat(controller, exchange)

    asyncio.run(controller.run(run))
    assert controller.attempts == (1 if reported_input is None else 2)


@pytest.mark.parametrize("exhausted", ["request", "rolling", "combined"])
def test_underestimate_charges_actual_and_blocks_only_exhausted_scope(
    exhausted: str,
) -> None:
    session = ProviderSession(
        input_estimate=lambda *_: 2,
        local_no_billing=True,
        max_input_tokens=8 if exhausted == "request" else 100,
        rolling_input_tokens=8 if exhausted == "rolling" else 100,
        rolling_output_tokens=4096,
    )
    controller = RequestExecutionController(
        RequestPolicy(),
        max_attempts=4,
        session=session,
        combined_limit=8 if exhausted == "combined" else None,
    )
    sends = 0

    async def exchange(attempt: ChatAttempt) -> object:
        nonlocal sends
        attempt.start()
        sends += 1
        return {
            "usage": {"prompt_tokens": 9 if sends == 1 else 2, "completion_tokens": 1}
        }

    async def run() -> None:
        await send_chat(controller, exchange)
        with pytest.raises(ProviderBudgetExceeded):
            await send_chat(controller, exchange)

    asyncio.run(controller.run(run))
    assert controller.attempts == sends == 1
    assert session.availability().input == (-1 if exhausted == "rolling" else 91)
    assert session.available_route(
        ("http://127.0.0.1:11434/v1", "synthetic", "structured")
    )
    other = RequestExecutionController(RequestPolicy(), max_attempts=4, session=session)
    if exhausted == "rolling":
        with pytest.raises(ProviderBudgetExceeded):
            asyncio.run(other.run(lambda: send_chat(other, exchange)))
        assert sends == 1
    else:
        asyncio.run(other.run(lambda: send_chat(other, exchange)))
        assert sends == 2


@pytest.mark.parametrize(
    "last_affordable",
    [
        "request_input",
        "rolling_input",
        "rolling_output",
        "request_cost",
        "rolling_cost",
        "deadline",
    ],
)
def test_fallback_preserves_last_affordable_recovery(
    last_affordable: str,
) -> None:
    session = ProviderSession(
        input_estimate=lambda _destination, model, _body: (
            6 if model == "synthetic" else 3
        ),
        cost_bound=lambda _destination, model, _body: 4 if model == "synthetic" else 3,
        max_input_tokens=13 if last_affordable == "request_input" else 100,
        rolling_input_tokens=13 if last_affordable == "rolling_input" else 100,
        rolling_output_tokens=1536 if last_affordable == "rolling_output" else 4096,
        max_request_cost=10 if last_affordable == "request_cost" else 100,
        rolling_cost=10 if last_affordable == "rolling_cost" else 100,
    )
    delays: list[float] = []
    sent: list[str] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    controller = RequestExecutionController(
        RequestPolicy(timeout_seconds=120 if last_affordable == "deadline" else 180),
        max_attempts=5,
        outstanding=3,
        session=session,
        sleep=sleep,
        jitter=lambda: 1.0,
    )

    async def exchange(attempt: ChatAttempt) -> object:
        attempt.start()
        sent.append(attempt.model)
        if not attempt.fallback_used:
            raise TransientChatFailure("4")
        return {"usage": {"prompt_tokens": 3, "completion_tokens": 2}}

    async def operation() -> None:
        controller.reserve_attempt()
        controller.reserve_attempt()
        await send_chat(controller, exchange, secondary="synthetic-secondary")

    asyncio.run(controller.run(operation))
    assert sent == ["synthetic", "synthetic-secondary"]
    assert delays == [4]
    assert (controller.attempts, controller.transport_retries) == (4, 1)


@pytest.mark.parametrize("open_route", [False, True])
def test_over_limit_retry_after_and_initial_open_route_accounting(
    open_route: bool,
) -> None:
    session = ProviderSession(
        input_estimate=lambda *_: 3,
        local_no_billing=True,
        max_input_tokens=100,
        rolling_input_tokens=100,
        rolling_output_tokens=4096,
        clock=lambda: 0.0,
    )
    if open_route:
        route = ("http://127.0.0.1:11434/v1", "synthetic", "structured")
        for _ in range(3):
            lease = session.enter_route(route)
            assert lease is not None
            session.finish_route(lease, "transient")
    sent: list[str] = []

    async def sleep(_delay: float) -> None:
        pytest.fail(
            "neither immediate OPEN selection nor over-limit Retry-After sleeps"
        )

    controller = RequestExecutionController(
        RequestPolicy(),
        max_attempts=5,
        outstanding=1,
        session=session,
        sleep=sleep,
    )

    async def exchange(attempt: ChatAttempt) -> object:
        attempt.start()
        sent.append(attempt.model)
        if not attempt.fallback_used:
            raise TransientChatFailure("6")
        return {"usage": {"prompt_tokens": 3, "completion_tokens": 2}}

    async def operation() -> object:
        return await send_chat(controller, exchange, secondary="synthetic-secondary")

    if open_route:
        asyncio.run(controller.run(operation))
        assert sent == ["synthetic-secondary"]
    else:
        with pytest.raises(ProviderRequestFailed, match="rate_limited"):
            asyncio.run(controller.run(operation))
        assert sent == ["synthetic"]
    assert controller.outstanding == 0
    assert (controller.attempts, controller.transport_retries) == (1, 0)


@pytest.mark.parametrize(
    ("remaining", "expected"),
    [
        (2.75, ["synthetic", "secondary"]),
        (4.25, ["synthetic", "synthetic", "secondary"]),
    ],
)
def test_recovery_projection_includes_the_second_backoff(
    monkeypatch, remaining, expected
):
    models, delays = [], []

    async def sleep(delay):
        nonlocal remaining
        delays.append(delay)
        remaining -= delay

    controller = RequestExecutionController(
        RequestPolicy(),
        max_attempts=5,
        sleep=sleep,
        jitter=lambda: 1.0 if not delays else 1.5,
        session=ProviderSession(
            local_no_billing=True,
            input_estimate=lambda *_: 2,
            max_input_tokens=100,
            rolling_input_tokens=100,
            rolling_output_tokens=4096,
        ),
    )
    monkeypatch.setattr(controller, "remaining", lambda: remaining)

    async def exchange(attempt):
        nonlocal remaining
        attempt.start()
        models.append(attempt.model)
        if attempt.model == "synthetic":
            if len(models) > 1:
                remaining -= attempt.timeout
            raise TransientChatFailure(timeout=True)
        return {"usage": {"prompt_tokens": 2, "completion_tokens": 1}}

    async def run():
        await controller.chat(
            destination="http://127.0.0.1:11434/v1",
            model="synthetic",
            secondary="secondary",
            capability="structured",
            body=b'{"model":"synthetic","max_tokens":768}',
            local=True,
            exchange=exchange,
            max_request_bytes=4096,
            attempt_timeout=1,
            protocol_usable=lambda _: True,
        )

    asyncio.run(controller.run(run))
    assert models == expected
    assert delays == ([0.5] if len(expected) == 2 else [0.5, 1.5])
