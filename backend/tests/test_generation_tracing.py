import asyncio
import json
from math import ceil

import httpx2
import pytest
from test_ollama_adapter import Workflow, completion
from test_ollama_agent import decide

from app.adapters.ollama import _rag_usage
from app.core import telemetry
from app.core.config import TraceSettings
from app.core.telemetry import Telemetry, span
from app.domain.agent import ProviderFailure

pytestmark = pytest.mark.usefixtures("synthetic_provider")


def test_physical_attempts_include_transport_retry_and_repair_once() -> None:
    lines: list[str] = []
    writer = Telemetry(TraceSettings(), sink=lines.append)
    workflow = Workflow()

    async def run() -> None:
        with span("grounded.answer", telemetry=writer):
            answer = await workflow.run(
                httpx2.Response(429),
                httpx2.Response(
                    200,
                    json=completion(
                        "invalid",
                        usage={"prompt_tokens": 10, "completion_tokens": 2},
                    ),
                ),
                httpx2.Response(
                    200,
                    json=completion(
                        usage={
                            "prompt_tokens": 12,
                            "completion_tokens": 3,
                            "prompt_tokens_details": {"cached_tokens": 4},
                        }
                    ),
                ),
            )
        assert answer.status == "answered"

    try:
        asyncio.run(run())
    finally:
        writer.close()

    first, invalid, repaired, root = [json.loads(line) for line in lines]
    children = (first, invalid, repaired)
    assert len(workflow.requests) == len(children)
    assert [row["name"] for row in children] == ["llm.generation"] * 3
    assert [row["attempt"] for row in children] == [1, 2, 3]
    assert [row["phase"] for row in children] == ["final", "final", "repair"]
    assert [row["input_tokens"] for row in children] == [None, 10, 12]
    assert [row["estimated_input_tokens"] for row in children] == [128, 128, 128]
    assert [row["reported_input_tokens"] for row in children] == [None, 10, 12]
    assert [row["input_estimation_delta_tokens"] for row in children] == [
        None,
        -118,
        -116,
    ]
    assert [row["output_tokens"] for row in children] == [None, 2, 3]
    assert [row["cached_tokens"] for row in children] == [None, None, 4]
    assert root["attempts"] == 3
    assert root["usage_reported_attempts"] == 2
    assert root["known_input_tokens"] == 22 and root["known_output_tokens"] == 5
    assert root["input_tokens"] is None and root["output_tokens"] is None
    assert first["status"] == "failed"
    assert all(row["trace_id"] == root["trace_id"] for row in children)
    assert all(row["parent_span_id"] == root["span_id"] for row in children)
    assert root["total_cost_usd"] is None


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ({"prompt_tokens": 25}, (25, None, None)),
        ({"prompt_tokens": True, "completion_tokens": 7}, (None, 7, None)),
        (
            {"completion_tokens": 0, "prompt_tokens_details": {"cached_tokens": 3}},
            (None, 0, 3),
        ),
        (
            {"prompt_tokens": 25, "prompt_tokens_details": {"cached_tokens": 26}},
            (25, None, None),
        ),
        ({"prompt_tokens": 129}, (129, None, None)),
        (
            {
                "completion_tokens": 7,
                "total_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 4},
            },
            (None, 7, None),
        ),
        ({"prompt_tokens": 25, "total_tokens": 20}, (None, None, None)),
        (
            {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 9},
            (None, None, None),
        ),
    ],
)
def test_partial_token_fields_are_measured_without_changing_hw8_usage(
    usage: dict[str, object], expected: tuple[int | None, int | None, int | None]
) -> None:
    lines: list[str] = []
    writer = Telemetry(TraceSettings.model_construct(), sink=lines.append)
    envelope = completion(usage=usage)
    workflow = Workflow()

    async def run() -> None:
        with span("grounded.answer", telemetry=writer):
            answer = await workflow.run(httpx2.Response(200, json=envelope))
        assert answer.status == "answered"

    try:
        asyncio.run(run())
    finally:
        writer.close()

    assert _rag_usage(envelope) is None
    attempt, root = [json.loads(line) for line in lines]
    fields = ("input_tokens", "output_tokens", "cached_tokens")
    assert tuple(attempt[field] for field in fields) == expected
    assert tuple(root[field] for field in fields) == expected
    input_tokens, output_tokens, cached_tokens = expected
    assert attempt["estimated_input_tokens"] == 128
    assert attempt["reported_input_tokens"] == input_tokens
    assert attempt["input_estimation_delta_tokens"] == (
        None if input_tokens is None else input_tokens - 128
    )
    assert (
        root["input_token_reported_attempts"],
        root["output_token_reported_attempts"],
        root["cached_token_reported_attempts"],
    ) == tuple(int(value is not None) for value in expected)
    assert (root["known_input_tokens"], root["known_output_tokens"]) == (
        input_tokens or 0,
        output_tokens or 0,
    )
    assert root["known_cached_tokens"] == (cached_tokens or 0)
    assert root["usage_reported_attempts"] == 0


def test_partial_agent_telemetry_does_not_admit_a_partial_decision() -> None:
    lines: list[str] = []
    writer = Telemetry(
        TraceSettings.model_construct(content_enabled=True), sink=lines.append
    )
    try:
        with span("agent.run", telemetry=writer):
            decision, requests = decide(
                httpx2.Response(200, json=completion(usage={"prompt_tokens": 25})),
                goal="Look up synthetic@example.test",
            )
    finally:
        writer.close()

    assert isinstance(decision, ProviderFailure) and decision.usage is None
    assert len(requests) == 1
    attempt, root = [json.loads(line) for line in lines]
    assert attempt["input_tokens"] == root["input_tokens"] == 25
    assert attempt["output_tokens"] is None and root["output_tokens"] is None
    assert root["input_token_reported_attempts"] == 1
    assert root["usage_reported_attempts"] == 0
    assert root["preview"] == "Look up [REDACTED_EMAIL]"
    assert "synthetic@example.test" not in "".join(lines)


def test_synthetic_p95_uses_completed_roots_and_reported_drop_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines: list[str] = []
    writer = Telemetry(TraceSettings.model_construct(), sink=lines.append)
    cohort: set[str] = set()
    try:
        for duration_ms in range(1, 21):
            # One intentional exporter drop among the samples. The per-process
            # counter is evidence of observed loss, not an unsampled latency.
            if duration_ms == 11:
                dropped_id = "1" * 32
                cohort.add(dropped_id)
                writer.enqueue(
                    {
                        "trace_id": dropped_id,
                        "name": "rag.answer",
                        "preview": "x" * 4096,
                    }
                )
            with monkeypatch.context() as clock:
                timestamps = iter((0, duration_ms * 1_000_000))
                clock.setattr(telemetry, "monotonic_ns", timestamps.__next__)
                with span("rag.answer", telemetry=writer) as root:
                    cohort.add(root.trace_id)
        with span("agent.run", telemetry=writer), span("tool.call"):
            pass
    finally:
        writer.close()

    rows = [json.loads(line) for line in lines]
    selected = [
        row
        for row in rows
        if row["name"] == "rag.answer"
        and row["trace_id"] in cohort
        and row["parent_span_id"] is None
        and row["status"] == "success"
    ]
    samples = sorted(row["total_latency_ms"] for row in selected)
    assert len(samples) == 20 and len(cohort) == 21
    assert samples[ceil(0.95 * len(samples)) - 1] == 19.0
    assert selected[-1]["export_dropped"] - selected[0]["export_dropped"] == 1
    assert selected[-1]["export_failures"] == selected[0]["export_failures"] == 0
