import asyncio
import json
from threading import Event

import pytest

from app.core.config import TraceSettings
from app.core.telemetry import Telemetry, correlation_ids, current_span, span


def test_usage_is_counted_once_per_physical_attempt() -> None:
    lines: list[str] = []
    telemetry = Telemetry(
        TraceSettings.model_construct(local_no_billing=True), lines.append
    )
    try:
        with span("rag.answer", telemetry=telemetry) as root:
            with span("retrieval.hybrid") as retrieval:
                retrieval.top_k = 3
                retrieval.hits = 1
                retrieval.mark_api_activity(local=True)
            with span("llm.generation") as failed:
                failed.status = "failed"
                failed.mark_api_activity(local=True)
            with span("llm.generation") as successful:
                successful.input_tokens = 13
                successful.output_tokens = 7
                successful.cached_tokens = 3
                successful.mark_api_activity(local=True)
    finally:
        telemetry.close()

    retrieval_row, failed_row, successful_row, root_row = map(json.loads, lines)
    assert retrieval_row["hits"] == 1
    assert failed_row["status"] == "failed"
    assert failed_row["input_tokens"] is None
    assert successful_row["cached_tokens"] == 3
    assert all(
        row["trace_id"] == root.trace_id and row["parent_span_id"] == root.span_id
        for row in (retrieval_row, failed_row, successful_row)
    )
    assert root_row["attempts"] == 2
    assert root_row["usage_reported_attempts"] == 1
    assert root_row["known_input_tokens"] == 13
    assert root_row["known_output_tokens"] == 7
    assert root_row["input_tokens"] is None and root_row["output_tokens"] is None
    assert root_row["known_cached_tokens"] == 3 and root_row["cached_tokens"] is None
    assert root_row["total_cost_usd"] == 0


def test_optional_preview_and_unavailable_cost() -> None:
    lines: list[str] = []
    exporter = Telemetry(
        TraceSettings.model_construct(content_enabled=True), lines.append
    )
    try:
        with span("agent.run", telemetry=exporter) as root:
            root.preview("Question with [REDACTED_EMAIL] " + "é" * 256)
            with span("llm.generation") as attempt:
                attempt.mark_api_activity(local=True)
                attempt.model = "sk-synthetic-key-in-model-label"
                attempt.finish_reason = "raw provider reason"
    finally:
        exporter.close()
    attempt_row, root_row = map(json.loads, lines)
    assert attempt_row["model"] is None and attempt_row["finish_reason"] is None
    assert attempt_row["cost_usd"] is None and root_row["total_cost_usd"] is None
    assert root_row["preview"].startswith("Question with [REDACTED_EMAIL]")
    assert len(root_row["preview"].encode()) <= 256

    lines.clear()
    exporter = Telemetry(TraceSettings.model_construct(), lines.append)
    try:
        with span("agent.run", telemetry=exporter) as root:
            root.preview("a redacted question")
    finally:
        exporter.close()
    root_row = json.loads(lines[0])
    assert "preview" not in root_row
    assert root_row["total_cost_usd"] == 0


def test_queue_pressure_and_sink_failure_are_isolated() -> None:
    lines: list[str] = []
    entered, release, completed = Event(), Event(), Event()

    def sink(line: str) -> None:
        if not entered.is_set():
            entered.set()
            release.wait(timeout=5)
            raise OSError("private diagnostic")
        lines.append(line)
        if len(lines) == 256:
            completed.set()

    exporter = Telemetry(TraceSettings.model_construct(), sink)
    try:
        with span("agent.run", telemetry=exporter):
            pass
        assert entered.wait(timeout=5)
        for _ in range(260):
            with span("rag.answer", telemetry=exporter):
                pass
        assert not lines
    finally:
        release.set()
        drained = completed.wait(timeout=5)
        exporter.close()
    assert drained
    next_row = json.loads(lines[0])
    assert next_row["export_dropped"] == 4
    assert next_row["export_failures"] == 1
    assert all("private diagnostic" not in line for line in lines)


def test_remote_context_and_cancellation_leave_parent_intact() -> None:
    trace_id, parent_id = "1" * 32, "2" * 16
    assert correlation_ids([trace_id], [parent_id]) == (trace_id, parent_id)
    assert correlation_ids([trace_id, trace_id], [parent_id]) is None
    assert correlation_ids([trace_id], ["0" * 16]) is None
    assert correlation_ids(["a" * 31 + "A"], [parent_id]) is None
    lines: list[str] = []
    exporter = Telemetry(TraceSettings.model_construct(), lines.append)
    try:
        with span("agent.run", telemetry=exporter) as root:
            with (
                pytest.raises(asyncio.CancelledError),
                span(
                    "tool.execute",
                    telemetry=exporter,
                    trace_id=trace_id,
                    parent_span_id=parent_id,
                    root=True,
                ) as remote,
            ):
                remote.tool_name = "search_incidents"
                assert current_span() is remote
                raise asyncio.CancelledError
            assert current_span() is root
        assert current_span() is None
    finally:
        exporter.close()
    tool, root_row = map(json.loads, lines)
    assert tool["trace_id"] == trace_id and tool["parent_span_id"] == parent_id
    assert tool["status"] == "cancelled"
    assert root_row["status"] == "success"
