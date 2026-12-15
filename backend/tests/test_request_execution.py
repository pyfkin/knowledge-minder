import asyncio
from datetime import UTC, datetime
from typing import Literal

import pytest

from app.adapters.request_execution import RequestExecutionController, RequestPolicy
from app.domain.grounded_answers import (
    AnswerDeadlineExceeded,
    ProviderBudgetExceeded,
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
