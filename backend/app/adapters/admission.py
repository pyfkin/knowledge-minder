from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Literal

from app.core.config import TraceSettings, load_budget_settings
from app.domain.grounded_answers import ProviderBudgetExceeded


def estimate_chat_input(_destination: str, _model: str, body: bytes) -> int:
    """Estimate from the whole UTF-8 request and allow for renderer overhead."""
    return (len(body) + 2) // 3 + 128


@dataclass(frozen=True, slots=True)
class Charge:
    input: int = 0
    output: int = 0
    cost: int = 0

    def __add__(self, other: Charge) -> Charge:
        return Charge(
            self.input + other.input, self.output + other.output, self.cost + other.cost
        )

    def __sub__(self, other: Charge) -> Charge:
        return Charge(
            self.input - other.input, self.output - other.output, self.cost - other.cost
        )


@dataclass(slots=True, eq=False)
class Reservation:
    admitted_at: float
    charge: Charge
    in_window: bool = True
    settled: bool = False


@dataclass(slots=True, eq=False)
class _Circuit:
    epoch: int = 0
    failures: int = 0
    opens_until: float | None = None
    probing: bool = False
    disabled: bool = False


@dataclass(frozen=True, slots=True)
class CircuitLease:
    circuit: _Circuit
    epoch: int
    probe: bool


type Route = tuple[str, str, str]
type ExchangeOutcome = Literal[
    "usable", "transient", "terminal", "interrupted", "unsent"
]
type ProbeOutcome = Literal["closed", "reopened", "inconclusive"]


class ProviderSession:
    """Atomic rolling admission and route health for one serving process or CLI run."""

    def __init__(
        self,
        *,
        local_no_billing: bool = False,
        input_estimate: Callable[[str, str, bytes], int | None] | None = None,
        cost_bound: Callable[[str, str, bytes], int | None] | None = None,
        max_input_tokens: int = 0,
        minimum_input_tokens: int = 1,
        rolling_input_tokens: int = 0,
        rolling_output_tokens: int = 0,
        max_request_cost: int = 0,
        rolling_cost: int = 0,
        window_seconds: float = 3600,
        capacity: int = 4096,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._input_estimate = input_estimate
        self._cost_bound = cost_bound
        self._local_no_billing = local_no_billing
        self.max_input_tokens = max_input_tokens
        self._minimum_input_tokens = minimum_input_tokens
        self.max_request_cost = max_request_cost
        self._limits = Charge(rolling_input_tokens, rolling_output_tokens, rolling_cost)
        self._window = window_seconds
        self._capacity = capacity
        self._clock = clock
        self._lock = Lock()
        self._entries: deque[Reservation] = deque()
        self._total = Charge()
        self._circuits: dict[Route, _Circuit] = {}

    def require_local(self, local: bool) -> None:
        if not (local and self._local_no_billing):
            raise ProviderBudgetExceeded("unpriced_provider")

    def require_generation_capacity(self, *, local: bool) -> None:
        # A custom pricing policy still needs the actual body at admission.
        if self._cost_bound is None:
            self.require_local(local)
        rolling = self.availability()
        if (
            min(self.max_input_tokens, rolling.input) < self._minimum_input_tokens
            or rolling.output <= 0
        ):
            raise ProviderBudgetExceeded("generation_budget_exhausted")

    def input_for(self, route: Route, body: bytes) -> int:
        estimate = (
            None
            if self._input_estimate is None
            else self._input_estimate(*route[:2], body)
        )
        if type(estimate) is not int or not 0 < estimate < 2**63:
            raise ProviderBudgetExceeded("input_estimate_unavailable")
        return estimate

    def cost_for(self, route: Route, body: bytes, *, local: bool) -> int:
        if self._cost_bound is None:
            self.require_local(local)
            return 0
        cost = self._cost_bound(*route[:2], body)
        if type(cost) is not int or not 0 <= cost < 2**63:
            raise ProviderBudgetExceeded("unpriced_provider")
        return cost

    def _expire(self, now: float) -> None:
        while self._entries and self._entries[0].admitted_at <= now - self._window:
            entry = self._entries.popleft()
            entry.in_window = False
            self._total -= entry.charge

    def availability(self, *, extra_entry: bool = False) -> Charge:
        with self._lock:
            self._expire(self._clock())
            if len(self._entries) + extra_entry >= self._capacity:
                raise ProviderBudgetExceeded("rolling_entries_exhausted")
            return self._limits - self._total

    def reserve(self, charge: Charge) -> Reservation:
        with self._lock:
            now = self._clock()
            self._expire(now)
            prospective = self._total + charge
            if (
                len(self._entries) >= self._capacity
                or prospective.input > self._limits.input
                or prospective.output > self._limits.output
                or prospective.cost > self._limits.cost
            ):
                raise ProviderBudgetExceeded("rolling_budget_exhausted")
            entry = Reservation(now, charge)
            self._entries.append(entry)
            self._total = prospective
            return entry

    def confirm_send(self, entry: Reservation) -> None:
        with self._lock:
            self._expire(self._clock())
            if (
                not entry.in_window
                or self._total.input > self._limits.input
                or self._total.output > self._limits.output
                or self._total.cost > self._limits.cost
            ):
                raise ProviderBudgetExceeded("rolling_budget_exhausted")

    def settle(
        self, entry: Reservation, charge: Charge, *, unsent: bool = False
    ) -> None:
        with self._lock:
            if entry.settled:
                return
            entry.settled = True
            if entry.in_window:
                self._total += charge - entry.charge
                if unsent:
                    self._entries.remove(entry)
                    entry.in_window = False
            entry.charge = charge

    def available_route(self, route: Route) -> bool:
        with self._lock:
            circuit = self._circuits.get(route)
            if circuit is None:
                return len(self._circuits) < 64
            return (
                not circuit.disabled
                and not circuit.probing
                and (
                    circuit.opens_until is None or circuit.opens_until <= self._clock()
                )
            )

    def enter_route(self, route: Route) -> CircuitLease | None:
        with self._lock:
            circuit = self._circuits.get(route)
            if circuit is None:
                if len(self._circuits) >= 64:
                    return None
                circuit = self._circuits[route] = _Circuit()
            if circuit.disabled or circuit.probing:
                return None
            if circuit.opens_until is not None:
                if self._clock() < circuit.opens_until:
                    return None
                circuit.probing = True
            return CircuitLease(circuit, circuit.epoch, circuit.probing)

    def finish_route(
        self, lease: CircuitLease, outcome: ExchangeOutcome
    ) -> ProbeOutcome | None:
        with self._lock:
            circuit = lease.circuit
            if circuit.epoch != lease.epoch:
                return None
            if lease.probe:
                circuit.probing = False
                circuit.epoch += 1
                if outcome == "unsent":
                    return None
                if outcome == "usable" and not circuit.disabled:
                    circuit.opens_until = None
                    circuit.failures = 0
                    return "closed"
                circuit.opens_until = self._clock() + 30
                return "reopened" if outcome == "transient" else "inconclusive"
            elif outcome == "transient":
                circuit.failures += 1
                if circuit.failures == 3:
                    circuit.epoch += 1
                    circuit.opens_until = self._clock() + 30
            elif outcome in {"usable", "terminal"}:
                circuit.failures = 0
        return None

    def disable_route(self, lease: CircuitLease) -> None:
        with self._lock:
            lease.circuit.disabled = True


_OVERRIDE: ContextVar[ProviderSession | None] = ContextVar(
    "provider_session", default=None
)


@contextmanager
def use_provider_session(session: ProviderSession) -> Iterator[None]:
    token = _OVERRIDE.set(session)
    try:
        yield
    finally:
        _OVERRIDE.reset(token)


def current_provider_session() -> ProviderSession | None:
    return _OVERRIDE.get()


def production_session(settings: TraceSettings) -> ProviderSession:
    session = current_provider_session()
    if session is not None:
        return session
    budget = load_budget_settings()
    return ProviderSession(
        local_no_billing=settings.local_no_billing,
        input_estimate=estimate_chat_input,
        minimum_input_tokens=estimate_chat_input("", "", b"x"),
        max_input_tokens=budget.max_input_tokens,
        rolling_input_tokens=budget.rolling_input_tokens,
        rolling_output_tokens=budget.rolling_output_tokens,
        max_request_cost=budget.max_request_cost_nanousd,
        rolling_cost=budget.rolling_cost_nanousd,
    )


def checked_usage(envelope: object) -> tuple[int | None, int | None]:
    if not isinstance(envelope, dict) or not isinstance(
        usage := envelope.get("usage"), dict
    ):
        return None, None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    prompt = prompt if type(prompt) is int and 0 <= prompt < 2**63 else None
    completion = (
        completion if type(completion) is int and 0 <= completion < 2**63 else None
    )
    if total is not None:
        if type(total) is not int or total < 0:
            return None, None
        if (
            prompt is not None
            and completion is not None
            and prompt + completion != total
        ):
            return None, None
        if prompt is not None and prompt > total:
            prompt = None
        if completion is not None and completion > total:
            completion = None
    return prompt, completion
