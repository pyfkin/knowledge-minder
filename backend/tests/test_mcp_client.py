import asyncio
import json
from contextlib import AsyncExitStack, asynccontextmanager

import httpx2
import pytest
from pydantic import SecretStr
from test_incident_triage import OfflineMcp
from test_mcp_server import running
from test_mcp_tools import CHUNK, INCIDENT, Dependencies, config

from app.core.config import McpClientSettings
from app.domain.agent import JsonObject, ToolError, ToolFailure
from app.incident_triage import _Resources
from app.mcp_server import client as mcp_client
from app.mcp_server import server
from app.mcp_server.client import open_mcp_executor
from app.mcp_server.contracts import SEARCH, TICKET


class Altered(OfflineMcp):
    def __init__(self, app, method, alter):
        super().__init__(app)
        self.method = method
        self.alter = alter

    async def handle_async_request(self, request):
        response = await super().handle_async_request(request)
        outgoing = json.loads(request.content)
        if outgoing["method"] != self.method:
            return response
        envelope = json.loads(await response.aread())
        return self.alter(envelope)


@asynccontextmanager
async def client(transport):
    resources = _Resources()
    stack = AsyncExitStack()
    try:
        yield await stack.enter_async_context(
            open_mcp_executor(
                McpClientSettings(bearer_token=SecretStr("offline-test-token")),
                resources.close_transport,
                transport=transport,
                run_io=resources.run_io,
                start_close=resources.start_close,
                trace_response_close=resources.trace_response_close,
            )
        )
    finally:
        await resources.finish(stack)


def test_direct_refusal_and_no_argument_coercion():
    async def scenario():
        app = server.create_app(config(), Dependencies().tools())
        transport = OfflineMcp(app)
        async with running(app), client(transport) as executor:
            read, _, ticket = await executor.list_tools()
            assert not executor.validate_arguments(
                read, JsonObject('{"query":"a","limit":1.0}')
            )
            assert not executor.validate_arguments(
                read, JsonObject.from_mapping({"query": "é" * 49})
            )
            draft = JsonObject.from_mapping(
                {"incident_id": str(INCIDENT), "update": "x", "plan": "y"}
            )
            assert executor.validate_arguments(ticket, draft)
            with pytest.raises(ToolFailure):
                await executor.execute(TICKET, draft)
            assert all(x["method"] != "tools/call" for x in transport.requests)

    asyncio.run(scenario())


def test_call_deadline_does_not_repeat_an_uncertain_dispatch(monkeypatch):
    monkeypatch.setattr(mcp_client, "CALL_SECONDS", 0.1)

    async def scenario():
        class LostResponse(OfflineMcp):
            async def handle_async_request(self, request):
                response = await super().handle_async_request(request)
                if json.loads(request.content)["method"] == "tools/call":
                    await response.aclose()
                    await asyncio.Event().wait()
                return response

        app = server.create_app(config(), Dependencies().tools())
        transport = LostResponse(app)
        async with running(app), client(transport) as executor:
            await executor.list_tools()
            with pytest.raises(ToolFailure, match="mcp_call_failed"):
                await executor.execute(SEARCH, JsonObject('{"query":"incident"}'))
        assert [item["method"] for item in transport.requests].count("tools/call") == 1
        assert transport.closed

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "drift", ["hint", "missing_hint", "page", "duplicate", "schema"]
)
def test_catalog_drift(drift):
    async def scenario():
        def alter(envelope):
            result = envelope["result"]
            tool = result["tools"][0]
            match drift:
                case "hint":
                    tool["annotations"]["destructiveHint"] = True
                case "missing_hint":
                    del tool["annotations"]["destructiveHint"]
                case "page":
                    result["nextCursor"] = "another-page"
                case "duplicate":
                    result["tools"][1] = tool
                case "schema":
                    tool["inputSchema"]["properties"]["limit"]["maximum"] = 4
            return httpx2.Response(200, json=envelope)

        app = server.create_app(config(), Dependencies().tools())
        transport = Altered(app, "tools/list", alter)
        async with running(app), client(transport) as executor:
            with pytest.raises(ToolFailure):
                await executor.list_tools()
        assert transport.closed

    asyncio.run(scenario())


@pytest.mark.parametrize("target", ["/other", "http://127.0.0.1:8002/mcp"])
def test_no_mcp_redirect(target):
    async def scenario():
        app = server.create_app(config(), Dependencies().tools())
        transport = Altered(
            app,
            "initialize",
            lambda _: httpx2.Response(307, headers={"Location": target}),
        )
        async with running(app), client(transport) as executor:
            with pytest.raises(ToolFailure):
                await executor.list_tools()
        assert [x["method"] for x in transport.requests] == ["initialize"]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "case",
    [
        "exact",
        "oversize",
        "invalid_oversize",
        "duplicate",
        "lossy",
        "compressed",
        "session",
        "sse",
        "wire_exact",
        "wire_over",
        "error",
    ],
)
def test_raw_result_before_size_compaction(case):
    async def scenario():
        def alter(envelope):
            match = {
                "incident_id": str(INCIDENT),
                "chunk_id": str(CHUNK),
                "ordinal": 0,
                "context_header": "é",
                "excerpt": "",
                "truncated": False,
            }
            content = {"matches": [match]}
            needed = 1024 - len(JsonObject.from_mapping(content).text.encode())
            match["excerpt"] = "x" * (
                needed + (case in {"oversize", "invalid_oversize"})
            )
            if case == "invalid_oversize":
                match["extra"] = "invalid"
            if case == "error":
                content = {
                    "error": "tool_unavailable",
                    "reason": "deadline_exceeded",
                    "guidance": "Report insufficient evidence if retrieval is unavailable.",
                }
            envelope["result"] = {
                "content": [],
                "isError": case == "error",
                "structuredContent": content,
            }
            raw = json.dumps(envelope).encode()
            headers = {"content-type": "application/json"}
            if case == "duplicate":
                raw = raw.replace(b'"ordinal": 0', b'"ordinal": 0, "ordinal": 0')
            if case == "lossy":
                raw = raw.replace(
                    b'"ordinal": 0', b'"ordinal": 0.000000000000000000000000000000001'
                )
                raw = raw.replace(
                    b"0.000000000000000000000000000000001", b"0.100000000000000001"
                )
            if case == "compressed":
                headers["content-encoding"] = "gzip"
            if case == "session":
                headers["mcp-session-id"] = "unexpected"
            if case == "sse":
                headers["content-type"] = "text/event-stream"
            if case.startswith("wire_"):
                raw += b" " * (16384 + (case == "wire_over") - len(raw))
            return httpx2.Response(200, headers=headers, content=raw)

        app = server.create_app(config(), Dependencies().tools())
        transport = Altered(app, "tools/call", alter)
        async with running(app), client(transport) as executor:
            await executor.list_tools()
            arguments = JsonObject('{"query":"x"}')
            if case in {"exact", "oversize", "wire_exact", "error"}:
                result = await executor.execute(SEARCH, arguments)
                if case == "error":
                    assert result.error is ToolError.UNAVAILABLE
                elif case == "oversize":
                    assert result.error is ToolError.OBSERVATION_TOO_LARGE
                else:
                    assert len(result.observation.text.encode()) == 1024
            else:
                with pytest.raises(ToolFailure):
                    await executor.execute(SEARCH, arguments)

    asyncio.run(scenario())


def test_sse_notification_acknowledgement_is_rejected():
    async def scenario():
        class SseAck(OfflineMcp):
            async def handle_async_request(self, request):
                response = await super().handle_async_request(request)
                if json.loads(request.content)["method"] == "notifications/initialized":
                    await response.aclose()
                    return httpx2.Response(
                        202, headers={"content-type": "text/event-stream"}
                    )
                return response

        app = server.create_app(config(), Dependencies().tools())
        transport = SseAck(app)
        async with running(app), client(transport) as executor:
            with pytest.raises(ToolFailure):
                await executor.list_tools()

    asyncio.run(scenario())
