import asyncio
from contextlib import asynccontextmanager

import httpx2
import pytest
from mcp import ClientSession, MCPError
from mcp.client.streamable_http import streamable_http_client
from test_mcp_tools import (
    CHUNK,
    INCIDENT,
    OTHER,
    RUNBOOK_ID,
    UNMAPPED,
    Dependencies,
    config,
)

from app.core.config import EmbeddingSettings
from app.database.retrieval import ChunkCandidate
from app.domain.agent import JsonObject
from app.domain.retrieval import RetrievedChunk
from app.mcp_server import server
from app.mcp_server.contracts import RUNBOOK, SEARCH, TICKET

URL = "http://127.0.0.1:8001/mcp"
AUTH = {"Authorization": "Bearer offline-test-token"}
POST = {
    **AUTH,
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


@asynccontextmanager
async def running(app):
    incoming = asyncio.Queue()
    outgoing = asyncio.Queue()
    before = asyncio.all_tasks()
    await incoming.put({"type": "lifespan.startup"})
    task = asyncio.create_task(
        app(
            {"type": "lifespan", "asgi": {"version": "3.0"}, "state": {}},
            incoming.get,
            outgoing.put,
        )
    )
    try:
        assert (await asyncio.wait_for(outgoing.get(), 3))[
            "type"
        ] == "lifespan.startup.complete"
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), trust_env=False
        ) as http:
            yield http
        assert http.is_closed
    finally:
        await incoming.put({"type": "lifespan.shutdown"})
        await asyncio.wait_for(task, 3)
        assert outgoing.get_nowait()["type"] == "lifespan.shutdown.complete"
        assert not asyncio.all_tasks() - before


@asynccontextmanager
async def client(http):
    http.headers.update(AUTH)
    async with (
        streamable_http_client(URL, http_client=http) as streams,
        ClientSession(*streams) as session,
    ):
        initialized = await session.initialize()
        assert initialized.server_info.name == "Knowledge Minder"
        yield session


def test_protocol_catalog_calls_resource_and_restart():
    async def scenario():
        deps = Dependencies()
        deps.chunks = (RetrievedChunk(CHUNK, INCIDENT, 0, "title", "incident", 0.1),)
        deps.runbook = (ChunkCandidate(CHUNK, RUNBOOK_ID, 0, "title", "do this"),)
        for _ in range(2):
            async with (
                running(server.create_app(config(), deps.tools())) as http,
                client(http) as session,
            ):
                tools = {tool.name: tool for tool in (await session.list_tools()).tools}
                assert set(tools) == {SEARCH, RUNBOOK, TICKET}
                assert (
                    tools[SEARCH].input_schema["properties"]["limit"]["type"]
                    == "integer"
                )
                for tool in tools.values():
                    assert tool.input_schema["additionalProperties"] is False
                    hints = tool.annotations
                    assert hints.open_world_hint is False
                    assert hints.destructive_hint == (tool.name == TICKET)
                    assert (
                        hints.read_only_hint
                        == hints.idempotent_hint
                        == (tool.name != TICKET)
                    )
                    assert (tool.output_schema is None) == (tool.name == TICKET)
                result = await session.call_tool(SEARCH, {"query": "incident"})
                assert not result.is_error
                assert result.structured_content["matches"][0]["chunk_id"] == str(CHUNK)
                result = await session.call_tool(
                    RUNBOOK, {"incident_id": str(INCIDENT)}
                )
                assert result.structured_content["chunks"][0]["content"] == "do this"
                before = (len(deps.queries), len(deps.reads))
                for name, args, expected in (
                    (
                        TICKET,
                        {
                            "incident_id": str(INCIDENT),
                            "update": "sensitive",
                            "plan": "review",
                        },
                        {
                            "error": "tool_unavailable",
                            "guidance": "Stop and request human approval.",
                            "reason": "approval_required",
                        },
                    ),
                    (
                        SEARCH,
                        {"query": "x", "limit": "CANARY"},
                        {
                            "error": "invalid_arguments",
                            "guidance": "Check the tool input schema and correct the arguments.",
                        },
                    ),
                ):
                    result = await session.call_tool(name, args)
                    assert result.is_error and result.structured_content == expected
                    assert "CANARY" not in result.model_dump_json()
                assert (len(deps.queries), len(deps.reads)) == before
                listed = (await session.list_resources()).resources
                assert [(str(r.uri), r.mime_type) for r in listed] == [
                    (server.HEALTH_URI, "application/json")
                ]
                (content,) = (await session.read_resource(server.HEALTH_URI)).contents
                assert content.text == '{"status":"ready"}'
                with pytest.raises(MCPError, match="Use service://health-summary"):
                    await session.read_resource("service://other")

    asyncio.run(scenario())


def test_recovery_guidance_through_mcp():
    async def scenario():
        deps = Dependencies()
        async with (
            running(server.create_app(config(), deps.tools())) as http,
            client(http) as session,
        ):
            result = await session.call_tool(SEARCH, {"query": "no similar incident"})
            assert not result.is_error
            assert result.structured_content == {
                "matches": [],
                "guidance": "Refine the query or report insufficient evidence.",
            }
            assert (
                len(JsonObject.from_mapping(result.structured_content).text.encode())
                <= 1024
            )
            for incident in (OTHER, UNMAPPED, INCIDENT):
                result = await session.call_tool(
                    RUNBOOK, {"incident_id": str(incident)}
                )
                assert result.is_error
                assert result.structured_content == {
                    "error": "tool_unavailable",
                    "guidance": "Use search_incidents to find a relevant incident, or report insufficient evidence.",
                }
                assert (
                    len(
                        JsonObject.from_mapping(result.structured_content).text.encode()
                    )
                    <= 1024
                )
        assert deps.reads == [(RUNBOOK_ID, "atlas")]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ([], 401),
        ([("authorization", "Bearer wrong")], 401),
        ([("authorization", "Bearer offline-test-token")] * 2, 401),
        ([*AUTH.items(), ("host", "localhost:8001")], 421),
        (
            [*AUTH.items(), ("host", "127.0.0.1:8001")] + [("host", "127.0.0.1:8001")],
            421,
        ),
        ([*AUTH.items(), ("origin", "http://example.test")], 403),
        (
            [*AUTH.items(), ("origin", URL.removesuffix("/mcp"))]
            + [("origin", URL.removesuffix("/mcp"))],
            403,
        ),
    ],
)
def test_gate_rejects_before_dispatch(headers, status):
    async def scenario():
        deps = Dependencies()
        async with running(server.create_app(config(), deps.tools())) as http:
            for method in ("POST", "GET", "DELETE"):
                response = await http.request(method, URL, headers=headers)
                assert response.status_code == status and not response.content
        assert not deps.queries and not deps.reads

    asyncio.run(scenario())


def test_raw_body_admission():
    async def scenario():
        deps = Dependencies()
        body = b'{"jsonrpc":"2.0","id":1,"method":"ping"}'
        full = body.ljust(8192)
        async with running(server.create_app(config(), deps.tools())) as http:
            allowed = {**POST, "Origin": URL.removesuffix("/mcp")}
            assert (
                await http.post(URL, headers=allowed, content=full)
            ).status_code == 200
            assert (
                await http.post(URL, headers=allowed, content=full + b" ")
            ).status_code == 413
            assert (
                await http.post(
                    URL, headers={**POST, "Content-Length": "8193"}, content=body
                )
            ).status_code == 413
            for headers in (POST, {**POST, "Content-Length": "1"}):

                async def chunks():
                    yield full
                    yield b" "

                assert (
                    await http.post(URL, headers=headers, content=chunks())
                ).status_code == 413
            for malformed in (
                b'{"method":"ping","method":"ping"}',
                b'{"number":1e-400}',
                b'{"number":1.00000000000000001}',
                b'{"number":NaN}',
                b'["ping"]',
                b'{"text":"\xff"}',
                b'{"jsonrpc":"2.0","method":"tools/call","id":1,"params":{"name":"search_incidents","arguments":{"query":"a","query":"b"}}}',
            ):
                assert (
                    await http.post(URL, headers=POST, content=malformed)
                ).status_code == 400
            invalid = await http.post(
                URL,
                headers=POST,
                json={
                    "jsonrpc": "2.0",
                    "method": "tools/call",
                    "id": 2,
                    "params": {"name": []},
                },
            )
            assert invalid.json()["error"]["code"] == -32602
        assert not deps.queries and not deps.reads

    asyncio.run(scenario())


def test_concurrent_dispatch_is_correlated(monkeypatch):
    async def scenario():
        deps = Dependencies()
        joined = asyncio.Barrier(2)
        reached = []

        async def retrieve(*, query):
            reached.append(query.text)
            await joined.wait()
            return (RetrievedChunk(CHUNK, INCIDENT, 0, "", query.text, 0.1),)

        monkeypatch.setattr(deps, "retrieve", retrieve)
        async with (
            running(server.create_app(config(), deps.tools())) as http,
            client(http) as session,
        ):
            results = await asyncio.wait_for(
                asyncio.gather(
                    session.call_tool(SEARCH, {"query": "first"}),
                    session.call_tool(SEARCH, {"query": "second"}),
                ),
                3,
            )
            assert [r.structured_content["matches"][0]["excerpt"] for r in results] == [
                "first",
                "second",
            ]
        assert sorted(reached) == ["first", "second"]

    asyncio.run(scenario())


@pytest.mark.parametrize("event", ["deadline", "disconnect"])
def test_interrupted_request_drains_owned_work(monkeypatch, event):
    async def scenario():
        deps = Dependencies()
        entered = asyncio.Event()
        closed = asyncio.Event()

        async def blocked(*, query):
            entered.set()
            try:
                await asyncio.Future()
            finally:
                closed.set()

        monkeypatch.setattr(deps, "retrieve", blocked)
        monkeypatch.setattr(server, "WORK_SECONDS", 0.25 if event == "deadline" else 30)
        async with running(server.create_app(config(), deps.tools())) as http:
            pending = asyncio.create_task(
                http.post(
                    URL,
                    headers=POST,
                    json={
                        "jsonrpc": "2.0",
                        "method": "tools/call",
                        "id": 1,
                        "params": {"name": SEARCH, "arguments": {"query": "blocked"}},
                    },
                )
            )
            await asyncio.wait_for(entered.wait(), 3)
            if event == "deadline":
                response = await asyncio.wait_for(pending, 3)
                assert response.json()["result"]["structuredContent"] == {
                    "error": "tool_unavailable",
                    "guidance": "Report insufficient evidence if retrieval is unavailable.",
                    "reason": "deadline_exceeded",
                }
                assert closed.is_set()
            else:
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
        assert closed.is_set()

    asyncio.run(scenario())


def test_dependency_timeout_and_unexpected_failure_are_distinct(monkeypatch):
    async def scenario():
        deps = Dependencies()

        async def retrieve(*, query):
            if query.text == "timeout":
                raise TimeoutError("PRIVATE")
            raise RuntimeError("PRIVATE")

        monkeypatch.setattr(deps, "retrieve", retrieve)
        async with (
            running(server.create_app(config(), deps.tools())) as http,
            client(http) as session,
        ):
            timeout = await session.call_tool(SEARCH, {"query": "timeout"})
            assert timeout.structured_content == {
                "error": "tool_unavailable",
                "guidance": "Report insufficient evidence if retrieval is unavailable.",
            }
            with pytest.raises(MCPError, match="^Internal server error$"):
                await session.call_tool(SEARCH, {"query": "unexpected"})

    asyncio.run(scenario())


def test_production_embedding_client_closes_when_server_deadline_expires(monkeypatch):
    from app.mcp_server import __main__ as process

    async def scenario():
        entered = asyncio.Event()
        stopped = asyncio.Event()

        async def hold_request(request):
            assert request.url.path == "/api/tags"
            entered.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(hold_request),
            base_url="http://127.0.0.1:11434",
            trust_env=False,
        ) as downstream:
            monkeypatch.setenv("TRACE_LOCAL_NO_BILLING", "true")
            monkeypatch.setattr(
                process, "load_embedding_settings", EmbeddingSettings.model_construct
            )
            monkeypatch.setattr(
                process, "make_embedding_http_client", lambda settings: downstream
            )
            monkeypatch.setattr(server, "WORK_SECONDS", 0.25)
            deps = Dependencies()
            tools = process.McpTools(config(), process._IncidentRetriever(), deps.read)
            async with (
                running(server.create_app(config(), tools)) as http,
                client(http) as session,
            ):
                result = await asyncio.wait_for(
                    session.call_tool(SEARCH, {"query": "blocked"}), 3
                )
                assert result.structured_content == {
                    "error": "tool_unavailable",
                    "guidance": "Report insufficient evidence if retrieval is unavailable.",
                    "reason": "deadline_exceeded",
                }
                assert entered.is_set() and stopped.is_set() and downstream.is_closed
                assert not deps.reads

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("header", "values"),
    [
        ("Mcp-Protocol-Version", ("2025-11-25", "2025-06-18")),
        (
            "Content-Type",
            ("application/json; charset=utf-8", "application/json; charset=iso-8859-1"),
        ),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_duplicate_transport_headers_rejected_before_tool_dispatch(
    header, values, reverse
):
    async def scenario():
        deps = Dependencies()
        request_headers = [
            (key, value) for key, value in POST.items() if key.lower() != header.lower()
        ]
        request_headers += [
            (header, value) for value in (values[::-1] if reverse else values)
        ]
        async with running(server.create_app(config(), deps.tools())) as http:
            response = await http.post(
                URL,
                headers=request_headers,
                json={
                    "jsonrpc": "2.0",
                    "method": "tools/call",
                    "id": 1,
                    "params": {"name": SEARCH, "arguments": {"query": "incident"}},
                },
            )
        assert (response.status_code, len(deps.queries), len(deps.reads)) == (400, 0, 0)

    asyncio.run(scenario())


@asynccontextmanager
async def cancelling_sdk_request(
    app, name, arguments, entered, monkeypatch, release=None, release_delay=0.0
):
    """Stop the SDK lifespan while the actual tool handler is suspended."""
    handler_ready = asyncio.Event()
    cancellation = asyncio.Event()
    original_deadline = server._work_deadline
    handler = None

    @asynccontextmanager
    async def observe_cancellation():
        nonlocal handler
        handler = asyncio.current_task()
        handler_ready.set()
        try:
            async with original_deadline():
                yield
        except asyncio.CancelledError:
            cancellation.set()
            raise

    async def release_on_cancellation():
        await handler_ready.wait()
        assert handler is not None
        while not handler.cancelling() and not handler.done():
            await asyncio.sleep(0)
        if release_delay:
            await asyncio.sleep(release_delay)
        release.set()

    monkeypatch.setattr(server, "_work_deadline", observe_cancellation)
    # The caller task is cancelled separately. The SDK lifespan owns the active tool.
    async with asyncio.TaskGroup() as observers:
        if release is not None:
            observers.create_task(release_on_cancellation())
        async with running(app) as http:
            request = asyncio.create_task(
                http.post(
                    URL,
                    headers=POST,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": name, "arguments": arguments},
                    },
                )
            )
            try:
                await asyncio.wait_for(entered.wait(), 3)
                yield
            finally:
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
    assert cancellation.is_set()


@pytest.mark.parametrize(
    "phase",
    [
        "request",
        "response",
        "client_close",
        "cleanup_timeout",
        "work_expiry_during_cleanup",
    ],
)
def test_sdk_external_cancellation_closes_production_embedding_resources(
    monkeypatch, phase
):
    from app.mcp_server import __main__ as process

    async def scenario():
        entered = asyncio.Event()
        stopped = asyncio.Event()
        stream_closed = asyncio.Event()
        transport_closed = asyncio.Event()
        release_close = asyncio.Event()
        closer_started = asyncio.Event()
        closer_cancelled = asyncio.Event()

        class Stream(httpx2.AsyncByteStream):
            async def __aiter__(self):
                if phase == "response":
                    entered.set()
                    try:
                        await asyncio.Future()
                    finally:
                        stopped.set()
                yield b'{"models":[]}'

            async def aclose(self):
                await asyncio.sleep(0)
                stream_closed.set()

        class Transport(httpx2.AsyncBaseTransport):
            async def handle_async_request(self, request):
                assert request.url.path == "/api/tags"
                if phase == "request":
                    entered.set()
                    try:
                        await asyncio.Future()
                    finally:
                        stopped.set()
                return httpx2.Response(200, stream=Stream())

            async def aclose(self):
                closer_started.set()
                if phase in (
                    "client_close",
                    "cleanup_timeout",
                    "work_expiry_during_cleanup",
                ):
                    entered.set()
                    try:
                        await release_close.wait()
                    except asyncio.CancelledError:
                        closer_cancelled.set()
                        raise
                await asyncio.sleep(0)
                transport_closed.set()

        downstream = httpx2.AsyncClient(
            transport=Transport(), base_url="http://127.0.0.1:11434", trust_env=False
        )
        monkeypatch.setenv("TRACE_LOCAL_NO_BILLING", "true")
        monkeypatch.setattr(
            process, "load_embedding_settings", EmbeddingSettings.model_construct
        )
        monkeypatch.setattr(
            process, "make_embedding_http_client", lambda settings: downstream
        )
        if phase == "cleanup_timeout":
            monkeypatch.setattr(server, "CLEANUP_SECONDS", 0.1)
        if phase == "work_expiry_during_cleanup":
            monkeypatch.setattr(server, "WORK_SECONDS", 0.5)
        deps = Dependencies()
        tools = process.McpTools(config(), process._IncidentRetriever(), deps.read)
        app = server.create_app(config(), tools)
        async with cancelling_sdk_request(
            app,
            SEARCH,
            {"query": "blocked"},
            entered,
            monkeypatch,
            release_close
            if phase in ("client_close", "work_expiry_during_cleanup")
            else None,
            # Start after SDK cancellation, then cross the original work deadline
            # while staying well inside the production five-second cleanup grace.
            release_delay=0.6 if phase == "work_expiry_during_cleanup" else 0.0,
        ):
            assert not transport_closed.is_set()

        assert (
            stopped.is_set(),
            stream_closed.is_set(),
            closer_started.is_set(),
            transport_closed.is_set(),
            downstream.is_closed,
        ) == (
            phase in ("request", "response"),
            phase != "request",
            True,
            phase != "cleanup_timeout",
            True,
        )
        assert closer_cancelled.is_set() == (phase == "cleanup_timeout")

    asyncio.run(scenario())


def test_sdk_external_cancellation_terminates_runbook_connection(monkeypatch):
    from app.database.retrieval import RunbookReader

    async def scenario():
        entered = asyncio.Event()
        terminated = asyncio.Event()
        closed = asyncio.Event()

        class Connection:
            async def fetch(self, query, *args):
                entered.set()
                await asyncio.Future()

            def terminate(self):
                terminated.set()

        @asynccontextmanager
        async def connect():
            try:
                yield Connection()
            finally:
                await asyncio.sleep(0)
                closed.set()

        deps = Dependencies()
        tools = server.McpTools(config(), deps, RunbookReader(connect).read)
        async with cancelling_sdk_request(
            server.create_app(config(), tools),
            RUNBOOK,
            {"incident_id": str(INCIDENT)},
            entered,
            monkeypatch,
        ):
            assert not terminated.is_set()

        assert terminated.is_set() and closed.is_set()

    asyncio.run(scenario())
