"""Bounded local export and context-local span composition for KM-030."""

import asyncio
import json
import re
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from ipaddress import ip_address
from queue import Empty, Full, Queue
from threading import Lock, Thread
from time import monotonic_ns
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

from app.core.config import TraceSettings
from app.core.guardrails import contains_sensitive

APP_VERSION = "0.1.0"
_ROOTS = {"grounded.answer", "rag.answer", "agent.run"}
_SPANS = _ROOTS | {
    "retrieval.hybrid",
    "llm.generation",
    "tool.call",
    "tool.execute",
    "source.read",
}
_STATUSES = {
    "success",
    "abstention",
    "awaiting_approval",
    "rejected",
    "failed",
    "timeout",
    "cancelled",
    "delivery_interrupted",
}
_PHASES = {"planning", "generation", "final", "rag_final", "repair", "agent"}
_TOOLS = {
    "get_source_excerpt",
    "search_incidents",
    "get_runbook_steps",
    "propose_ticket_update",
}
_FINISH_REASONS = {"stop", "length", "tool_calls", "function_call", "content_filter"}
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")
_TRACE = re.compile(r"[0-9a-f]{32}")
_PARENT = re.compile(r"[0-9a-f]{16}")
_ACTIVE: ContextVar[Span | None] = ContextVar("active_trace_span", default=None)
_RECORD_LIMIT = 4096
_CLOSED_DRAIN_SECONDS = 1.0
_COUNT_LIMIT = (1 << 63) - 1


def new_trace_id() -> str:
    return uuid4().hex


def correlation_ids(
    trace_values: Sequence[str], parent_values: Sequence[str]
) -> tuple[str, str] | None:
    if len(trace_values) != 1 or len(parent_values) != 1:
        return None
    trace_id, parent_id = trace_values[0], parent_values[0]
    if (
        _TRACE.fullmatch(trace_id) is None
        or _PARENT.fullmatch(parent_id) is None
        or trace_id == "0" * 32
        or parent_id == "0" * 16
    ):
        return None
    return trace_id, parent_id


def is_local_endpoint(url: str) -> bool:
    """Local endpoints qualify only with the explicit no-billing setting."""
    try:
        parsed = urlsplit(url)
        return parsed.scheme == "http" and ip_address(parsed.hostname or "").is_loopback
    except ValueError:
        return False


def _stderr(line: str) -> None:
    sys.stderr.write(line)
    sys.stderr.flush()


class Telemetry:
    """One bounded writer owned by the application, never by a request."""

    def __init__(
        self, settings: TraceSettings, sink: Callable[[str], None] | None = None
    ) -> None:
        self.settings = settings
        self._sink = _stderr if sink is None else sink
        self._queue: Queue[dict[str, object]] = Queue(maxsize=256)
        self._counters = Lock()
        self._drain_deadline_ns: int | None = None
        self._drops = 0
        self._failures = 0
        self._writer = Thread(target=self._write, name="trace-jsonl", daemon=True)
        self._writer.start()

    def enqueue(self, record: dict[str, object]) -> None:
        with self._counters:
            if self._drain_deadline_ns is not None:
                self._drops += 1
                return
            try:
                self._queue.put_nowait(record)
            except Full:
                self._drops += 1

    def close(self) -> None:
        deadline = self._begin_close()
        if deadline is not None:
            self._join(deadline)

    async def aclose(self) -> None:
        deadline = self._begin_close()
        if deadline is not None:
            await asyncio.to_thread(self._join, deadline)

    def _begin_close(self) -> int | None:
        with self._counters:
            if self._drain_deadline_ns is not None:
                return None
            deadline = monotonic_ns() + int(_CLOSED_DRAIN_SECONDS * 1_000_000_000)
            self._drain_deadline_ns = deadline
            return deadline

    def _join(self, deadline: int) -> None:
        self._writer.join(timeout=max(0.0, (deadline - monotonic_ns()) / 1_000_000_000))

    def _write(self) -> None:
        while True:
            try:
                record = self._queue.get(timeout=0.05)
            except Empty:
                with self._counters:
                    if self._drain_deadline_ns is not None and self._queue.empty():
                        return
                continue
            with self._counters:
                record["export_dropped"] = self._drops
                record["export_failures"] = self._failures
            try:
                line = json.dumps(
                    record, ensure_ascii=True, separators=(",", ":"), allow_nan=False
                )
                if len(line) + 1 > _RECORD_LIMIT:
                    with self._counters:
                        self._drops += 1
                    continue
                # Admit each write after serialization. An already-admitted sink
                # call can block, but it never permits the next queued write to
                # begin after expiry.
                with self._counters:
                    deadline = self._drain_deadline_ns
                    if deadline is not None and monotonic_ns() >= deadline:
                        self._drops += 1 + self._queue.qsize()
                        return
                self._sink(line + "\n")
            except Exception:  # noqa: BLE001 - Isolate sink failure from request work.
                with self._counters:
                    self._failures += 1


@dataclass(slots=True)
class _Usage:
    attempts: int = 0
    known: int = 0
    input_known: int = 0
    output_known: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_known: int = 0
    cached_tokens: int = 0
    unpriced: bool = False
    preview: str | None = None
    circuit_skips: int = 0
    circuit_probe_outcomes: dict[str, int] = field(
        default_factory=lambda: {"closed": 0, "reopened": 0, "inconclusive": 0}
    )
    budget_denials: int = 0

    def record(self) -> dict[str, object]:
        return {
            "attempts": self.attempts,
            "usage_reported_attempts": self.known,
            "input_token_reported_attempts": self.input_known,
            "output_token_reported_attempts": self.output_known,
            "known_input_tokens": self.input_tokens,
            "known_output_tokens": self.output_tokens,
            "input_tokens": (
                self.input_tokens if self.attempts == self.input_known else None
            ),
            "output_tokens": (
                self.output_tokens if self.attempts == self.output_known else None
            ),
            "cached_token_reported_attempts": self.cached_known,
            "known_cached_tokens": self.cached_tokens,
            "cached_tokens": (
                self.cached_tokens
                if self.cached_known and self.attempts == self.cached_known
                else None
            ),
        }


def _count(value: int | None) -> int | None:
    return value if type(value) is int and 0 <= value <= _COUNT_LIMIT else None


def safe_model_label(value: str | None) -> str | None:
    if value is None or not _MODEL.fullmatch(value) or contains_sensitive(value):
        return None
    return value


@dataclass(slots=True)
class Span:
    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    telemetry: Telemetry | None
    _usage: _Usage
    status: str | None = None
    top_k: int | None = None
    hits: int | None = None
    tool_name: str | None = None
    tool_dispatched: bool | None = None
    model: str | None = None
    attempt: int | None = None
    phase: str | None = None
    input_tokens: int | None = None
    estimated_input_tokens: int | None = None
    reported_input_for_estimate: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    finish_reason: str | None = None
    fallback_used: bool = False
    cache_lookups: int = 0
    cache_misses: int = 0
    cache_hits: int = 0
    _api_cost: Literal["unavailable", "known_zero"] | None = None

    @property
    def content_enabled(self) -> bool:
        return self.telemetry is not None and self.telemetry.settings.content_enabled

    def preview(self, scrubbed: str) -> None:
        """Receive a model-bound preview that has passed the content guard."""
        if self.content_enabled:
            self._usage.preview = scrubbed.encode("utf-8")[:256].decode(
                "utf-8", "ignore"
            )

    def mark_api_activity(self, *, local: bool) -> None:
        if (
            self.telemetry is not None
            and self.telemetry.settings.local_no_billing
            and local
        ):
            if self._api_cost is None:
                self._api_cost = "known_zero"
            return
        self._api_cost = "unavailable"
        self._usage.unpriced = True

    def note_recovery(self, name: str) -> None:
        if name == "circuit_skips":
            self._usage.circuit_skips += 1
        elif name == "budget_denials":
            self._usage.budget_denials += 1

    def note_probe(self, outcome: str) -> None:
        counts = self._usage.circuit_probe_outcomes
        if outcome in counts:
            counts[outcome] += 1

    def _generation_fields(self) -> dict[str, object]:
        input_tokens, output_tokens = (
            _count(self.input_tokens),
            _count(self.output_tokens),
        )
        cached_tokens = _count(self.cached_tokens)
        estimate = _count(self.estimated_input_tokens)
        reported_input = _count(self.reported_input_for_estimate)
        if (
            input_tokens is not None
            and cached_tokens is not None
            and cached_tokens > input_tokens
        ):
            cached_tokens = None
        if self._api_cost is None:
            self.mark_api_activity(local=False)
        self._usage.attempts += 1
        if input_tokens is not None and output_tokens is not None:
            self._usage.known += 1
        if input_tokens is not None:
            self._usage.input_known += 1
            self._usage.input_tokens += input_tokens
        if output_tokens is not None:
            self._usage.output_known += 1
            self._usage.output_tokens += output_tokens
        if cached_tokens is not None:
            self._usage.cached_known += 1
            self._usage.cached_tokens += cached_tokens
        return {
            "model": safe_model_label(self.model),
            "attempt": _count(self.attempt),
            "phase": self.phase if self.phase in _PHASES else None,
            "input_tokens": input_tokens,
            "estimated_input_tokens": estimate,
            "reported_input_tokens": reported_input,
            "input_estimation_delta_tokens": (
                reported_input - estimate
                if reported_input is not None and estimate is not None
                else None
            ),
            "output_tokens": output_tokens,
            "cached_tokens": cached_tokens,
            "finish_reason": self.finish_reason
            if self.finish_reason in _FINISH_REASONS
            else None,
            "cost_usd": 0 if self._api_cost == "known_zero" else None,
            "cost_status": self._api_cost,
            "fallback_used": self.fallback_used,
        }

    def _finish(self, started_ns: int, inferred: str) -> None:
        if self.telemetry is None:
            return
        latency = (monotonic_ns() - started_ns) / 1_000_000
        record: dict[str, object] = {
            "schema": "km.trace.v1",
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "tenant_id": self.telemetry.settings.tenant_id,
            "app_version": APP_VERSION,
            "latency_ms": latency,
            "status": self.status if self.status in _STATUSES else inferred,
        }
        if self.name == "llm.generation":
            record.update(self._generation_fields())
        elif self.name == "retrieval.hybrid":
            record.update(top_k=_count(self.top_k), hits=_count(self.hits))
        elif self.name in {"tool.call", "tool.execute"}:
            record["tool_name"] = self.tool_name if self.tool_name in _TOOLS else None
            if self.name == "tool.call":
                record["dispatched"] = self.tool_dispatched
        elif self.name in _ROOTS:
            record.update(self._usage.record())
            record.update(
                circuit_skips=self._usage.circuit_skips,
                circuit_probes=sum(self._usage.circuit_probe_outcomes.values()),
                circuit_probe_outcomes=self._usage.circuit_probe_outcomes.copy(),
                budget_denials=self._usage.budget_denials,
            )
            if self.name == "rag.answer":
                record.update(
                    cache_lookups=_count(self.cache_lookups),
                    cache_misses=_count(self.cache_misses),
                    cache_hits=_count(self.cache_hits),
                )
            record.update(
                total_latency_ms=latency,
                total_cost_usd=None if self._usage.unpriced else 0,
                cost_status="unavailable" if self._usage.unpriced else "known_zero",
            )
            if self._usage.preview is not None:
                record["preview"] = self._usage.preview
        if self.name in _SPANS:
            self.telemetry.enqueue(record)


def current_span() -> Span | None:
    return _ACTIVE.get()


@contextmanager
def span(
    name: str,
    *,
    telemetry: Telemetry | None = None,
    trace_id: str | None = None,
    parent_span_id: str | None = None,
    root: bool = False,
) -> Iterator[Span]:
    parent = current_span()
    if root or trace_id is not None or parent_span_id is not None:
        parent = None
    if parent is not None:
        telemetry = parent.telemetry if telemetry is None else telemetry
        trace_id, parent_span_id = parent.trace_id, parent.span_id
    elif (
        trace_id is None
        or _TRACE.fullmatch(trace_id) is None
        or trace_id == "0" * 32
        or (
            parent_span_id is not None
            and correlation_ids((trace_id,), (parent_span_id,)) is None
        )
    ):
        trace_id, parent_span_id = new_trace_id(), None
    frame = Span(
        name,
        trace_id,
        uuid4().hex[:16],
        parent_span_id,
        telemetry,
        parent._usage if parent is not None else _Usage(),
    )
    token = _ACTIVE.set(frame)
    started_ns = monotonic_ns()
    inferred = "failed"
    try:
        yield frame
        inferred = "success"
    except asyncio.CancelledError, KeyboardInterrupt:
        inferred = "cancelled"
        raise
    except TimeoutError:
        inferred = "timeout"
        raise
    finally:
        _ACTIVE.reset(token)
        frame._finish(started_ns, inferred)
