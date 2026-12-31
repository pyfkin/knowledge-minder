import asyncio
import json
from unittest.mock import AsyncMock, Mock

import httpx2
from test_hybrid_retrieval import VECTOR
from test_incident_triage import OfflineMcp
from test_mcp_client import client
from test_mcp_server import POST, URL, running
from test_mcp_tools import Dependencies, config

from app.core.config import TraceSettings
from app.core.telemetry import Telemetry, span
from app.domain.agent import JsonObject
from app.mcp_server import server
from app.mcp_server.contracts import SEARCH
from app.mcp_server.tools import McpTools
from app.services.retrieval import HybridRetriever


class CorrelationHop(OfflineMcp):
    def __init__(self, app):
        super().__init__(app)
        self.calls = []

    async def handle_async_request(self, request):
        method = json.loads(request.content)["method"]
        if method != "tools/call":
            assert "x-trace-id" not in request.headers
            assert "x-parent-span-id" not in request.headers
        else:
            trace = request.headers.get_list("x-trace-id")
            parent = request.headers.get_list("x-parent-span-id")
            self.calls.append((trace, parent))
            if len(self.calls) == 2:
                # Inject a duplicate on the server side of an otherwise valid
                # hop. Authorization and JSON-RPC payload are unaltered.
                request.headers = httpx2.Headers(
                    [
                        *request.headers.multi_items(),
                        ("x-parent-span-id", parent[0]),
                    ]
                )
            elif len(self.calls) == 3:
                request.headers["x-trace-id"] = "0" * 32
        return await super().handle_async_request(request)


def test_authenticated_sdk_hop_carries_only_the_current_tool_correlation():
    client_lines: list[str] = []
    server_lines: list[str] = []
    client_trace = Telemetry(
        TraceSettings.model_construct(tenant_id="caller"), client_lines.append
    )
    server_trace = Telemetry(
        TraceSettings.model_construct(tenant_id="receiver"), server_lines.append
    )
    reader = Mock(read=AsyncMock(return_value=((), ())))

    async def scenario():
        retriever = HybridRetriever(
            embedder=Mock(embed=AsyncMock(return_value=(VECTOR,))), reader=reader
        )
        deps = Dependencies()
        settings = config()
        app = server.create_app(
            settings, McpTools(settings, retriever, deps.read), telemetry=server_trace
        )
        hop = CorrelationHop(app)
        args = JsonObject.from_mapping({"query": "incident"})
        async with running(app) as http, client(hop) as executor:
            denied = await http.post(
                URL,
                headers={
                    **POST,
                    "Authorization": "Bearer invalid",
                    "X-Trace-Id": "1" * 32,
                    "X-Parent-Span-Id": "2" * 16,
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": SEARCH, "arguments": {"query": "incident"}},
                },
            )
            assert denied.status_code == 401
            assert reader.read.await_count == 0
            with span("agent.run", telemetry=client_trace, root=True):
                await executor.list_tools()
                for _ in range(4):
                    result = await executor.execute(SEARCH, args)
                    assert not result.error
            result = await executor.execute(SEARCH, args)
            assert not result.error
            assert hop.calls[-1] == ([], [])
        assert reader.read.await_count == 5
        assert hop.closed

    try:
        asyncio.run(scenario())
    finally:
        client_trace.close()
        server_trace.close()
    caller_records = [json.loads(line) for line in client_lines]
    receiver_records = [json.loads(line) for line in server_lines]
    root = next(row for row in caller_records if row["name"] == "agent.run")
    calls = [row for row in caller_records if row["name"] == "tool.call"]
    executions = [row for row in receiver_records if row["name"] == "tool.execute"]
    retrievals = [row for row in receiver_records if row["name"] == "retrieval.hybrid"]
    assert len(calls) == 4 and len(executions) == len(retrievals) == 5
    assert all(row["trace_id"] == root["trace_id"] for row in calls)
    assert all(row["parent_span_id"] == root["span_id"] for row in calls)
    assert all(row["tool_name"] == SEARCH for row in calls + executions)
    assert all(row["tenant_id"] == "caller" for row in caller_records)
    assert all(row["tenant_id"] == "receiver" for row in receiver_records)
    for index in (0, 3):
        assert executions[index]["trace_id"] == root["trace_id"]
        assert executions[index]["parent_span_id"] == calls[index]["span_id"]
    for index in (1, 2, 4):
        assert executions[index]["trace_id"] != root["trace_id"]
        assert executions[index]["parent_span_id"] is None
    for execution, retrieval in zip(executions, retrievals, strict=True):
        assert retrieval["trace_id"] == execution["trace_id"]
        assert retrieval["parent_span_id"] == execution["span_id"]
        assert retrieval["top_k"] == 3 and retrieval["hits"] == 0
