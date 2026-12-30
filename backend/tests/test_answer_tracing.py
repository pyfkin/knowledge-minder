import asyncio
import json
import re
from threading import Event
from uuid import UUID

import httpx2
import pytest
from fastapi.testclient import TestClient

from app import main
from app.adapters.admission import ProviderSession
from app.core.config import TraceSettings
from app.core.telemetry import Telemetry
from app.domain.grounded_answers import AnswerDeadlineExceeded
from app.routers import answers
from app.schemas.answers import RagFinalAnswer

QUESTION = {
    "question": "When does training start?",
    "service_name": "atlas",
    "document_ids": [str(UUID(int=1))],
}


def test_trace_header_matches_answer_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    lines: list[str] = []
    entered, release = Event(), Event()

    def sink(line: str) -> None:
        entered.set()
        if not release.wait(5):
            raise TimeoutError
        lines.append(line)

    writer = Telemetry(TraceSettings(), sink=sink)
    monkeypatch.setattr(main, "Telemetry", lambda _: writer)
    expire = False

    async def result(*_):
        if expire:
            raise AnswerDeadlineExceeded
        return RagFinalAnswer(
            answer="Insufficient evidence.",
            citations=(),
            insufficient_evidence=True,
            reasoning="No matching source.",
            missing_information=("Training notice",),
        )

    monkeypatch.setattr(answers.RagAnswerResponse, "_result", result)
    with TestClient(main.app) as client:
        try:
            final = client.post(
                "/api/v2/answers", json=QUESTION, headers={"X-Trace-Id": "a" * 32}
            )
            assert entered.wait(1)
            expire = True
            timeout = client.post("/api/v2/answers", json=QUESTION)
            invalid = client.post("/api/v2/answers", json={})
            oversized = client.post("/api/v2/answers", content=b"x" * 8193)
            health = client.get("/health")
            assert not lines
        finally:
            release.set()

    assert final.status_code == timeout.status_code == 200
    assert "event: final" in final.text
    assert "event: error" in timeout.text and "deadline_exceeded" in timeout.text
    assert (invalid.status_code, oversized.status_code, health.status_code) == (
        422,
        413,
        200,
    )
    trace_ids = [r.headers["x-trace-id"] for r in (final, timeout, invalid, oversized)]
    assert len(set(trace_ids)) == len(trace_ids)
    assert all(re.fullmatch(r"[a-f0-9]{32}", value) for value in trace_ids)
    assert trace_ids[0] != "a" * 32
    assert re.fullmatch(r"[a-f0-9]{32}", health.headers["x-trace-id"])
    records = [json.loads(line) for line in lines]
    assert [(row["trace_id"], row["status"]) for row in records] == list(
        zip(trace_ids, ("abstention", "timeout", "rejected", "rejected"), strict=True)
    )
    assert all(row["name"] == "rag.answer" for row in records)


def test_disconnect_closes_work_before_emitting_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines: list[str] = []
    writer = Telemetry(TraceSettings(), sink=lines.append)
    monkeypatch.setattr(main.app.state, "telemetry", writer, raising=False)
    monkeypatch.setattr(
        main.app.state, "provider_session", ProviderSession(), raising=False
    )

    async def scenario() -> None:
        entered = asyncio.Event()
        closed = asyncio.Event()

        async def result(*_):
            entered.set()
            try:
                await asyncio.Future()
            finally:
                closed.set()

        monkeypatch.setattr(answers.RagAnswerResponse, "_result", result)
        request = httpx2.Request("POST", "http://local/api/v2/answers", json=QUESTION)
        first = True
        messages = []

        async def receive():
            nonlocal first
            if first:
                first = False
                return {"type": "http.request", "body": request.content}
            await entered.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            messages.append(message)

        async with asyncio.timeout(3):
            await main.app(
                {
                    "type": "http",
                    "asgi": {"version": "3.0", "spec_version": "2.4"},
                    "http_version": "1.1",
                    "scheme": "http",
                    "method": "POST",
                    "path": "/api/v2/answers",
                    "query_string": b"",
                    "headers": [
                        (name.lower(), value) for name, value in request.headers.raw
                    ],
                },
                receive,
                send,
            )
        assert closed.is_set()
        assert [message["type"] for message in messages] == ["http.response.start"]
        assert not {task.get_name() for task in asyncio.all_tasks()} & {
            "answer-workflow",
            "answer-listener",
        }

    try:
        asyncio.run(scenario())
    finally:
        writer.close()
    (record,) = [json.loads(line) for line in lines]
    assert record["status"] == "delivery_interrupted"
