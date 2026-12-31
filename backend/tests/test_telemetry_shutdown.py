import asyncio
import json
from io import BytesIO, StringIO
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi import FastAPI

from app import incident_triage, main
from app.core.config import TraceSettings
from app.core.telemetry import Telemetry


def test_shutdown_drains_off_fastapi_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = Event(), Event()

    def sink(_: str) -> None:
        entered.set()
        release.wait(5)

    writer = Telemetry(TraceSettings.model_construct(), sink)
    monkeypatch.setattr("app.core.telemetry._CLOSED_DRAIN_SECONDS", 0.05)
    monkeypatch.setattr(main, "Telemetry", lambda _: writer)

    async def scenario() -> None:
        heartbeat = asyncio.Event()
        async with main.lifespan(FastAPI()):
            writer.enqueue({"sequence": 1})
            assert await asyncio.to_thread(entered.wait, 2)
            asyncio.get_running_loop().call_soon(heartbeat.set)

        assert heartbeat.is_set()

    try:
        asyncio.run(scenario())
    finally:
        release.set()
        writer.close()


def test_shutdown_starts_no_queued_sink_write_after_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release, completed = Event(), Event(), Event()
    attempts: list[int] = []

    def sink(line: str) -> None:
        sequence = json.loads(line)["sequence"]
        attempts.append(sequence)
        if sequence == 1:
            entered.set()
            release.wait(5)
            completed.set()

    monkeypatch.setattr("app.core.telemetry._CLOSED_DRAIN_SECONDS", 0.05)
    writer = Telemetry(TraceSettings.model_construct(), sink)
    try:
        writer.enqueue({"sequence": 1})
        assert entered.wait(2)
        writer.enqueue({"sequence": 2})
        writer.close()
        assert not completed.is_set()
        assert attempts == [1]
    finally:
        release.set()
        writer._writer.join(timeout=2)

    assert completed.is_set() and not writer._writer.is_alive()
    assert attempts == [1]


def test_cli_publishes_and_flushes_result_before_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Output(StringIO):
        flushed = False

        def flush(self) -> None:
            self.flushed = True
            super().flush()

    output = Output()
    expected: dict[str, object] = {"reason": "completed", "evidence": []}

    async def workflow(raw: bytes) -> dict[str, object]:
        assert raw == b"goal"
        return expected

    def close() -> None:
        assert output.getvalue() == json.dumps(expected, separators=(",", ":")) + "\n"
        assert output.flushed

    writer = Telemetry(TraceSettings.model_construct(), sink=lambda _: None)
    actual_close = writer.close
    monkeypatch.setattr(writer, "close", close)
    monkeypatch.setattr(incident_triage, "Telemetry", lambda _: writer)
    monkeypatch.setattr(incident_triage, "run_triage", workflow)
    monkeypatch.setattr(
        incident_triage.sys, "stdin", SimpleNamespace(buffer=BytesIO(b"goal"))
    )
    monkeypatch.setattr(incident_triage.sys, "stdout", output)
    try:
        assert incident_triage.main() == 0
    finally:
        actual_close()
