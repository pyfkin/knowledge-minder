import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Literal

from app.domain.grounded_answers import (
    AnswerDeadlineExceeded,
    ProviderBudgetExceeded,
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


class RequestExecutionController:
    def __init__(
        self,
        policy: RequestPolicy,
        *,
        max_attempts: Literal[4, 5],
        outstanding: int = 0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now: Callable[[], datetime] = utc_now,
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
        self._stopped = False
        self._sleep = sleep
        self._now = now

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
        finally:
            self._timer = None

    def stop_for_cleanup(self) -> None:
        """The owner cancels the task and bounds cleanup separately."""
        if self._timer is None or self._stopped:
            return
        self._stopped = True
        if not self._timer.expired():
            self._timer.reschedule(None)

    def remaining(self) -> float:
        if self._timer is None or self._deadline is None:
            raise ProviderBudgetExceeded("inactive_workflow")
        if self._stopped:
            raise asyncio.CancelledError
        if self._timer.expired():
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
        remaining = self.remaining()
        indicated = self._retry_after_seconds(retry_after)
        if indicated > self.policy.max_retry_after:
            raise ProviderRequestFailed("rate_limited")
        if self.transport_retries >= len(self.policy.transport_backoffs):
            raise ProviderRequestFailed("transport_retries_exhausted")
        self._check_attempt()
        delay = max(self.policy.transport_backoffs[self.transport_retries], indicated)
        if delay >= remaining:
            raise AnswerDeadlineExceeded("retry_exceeds_deadline")
        self.transport_retries += 1
        await self._sleep(delay)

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
