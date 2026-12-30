import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from logging import CRITICAL, WARNING, getLogger

import httpx2
from anyio import BrokenResourceError, ClosedResourceError
from mcp import ClientSession, MCPError
from mcp.client.streamable_http import streamable_http_client
from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS
from pydantic import ValidationError

from app.adapters.ollama import read_bounded_body
from app.adapters.ollama_agent import CloseResponse, ResponseTrace, RunIO, StartClose
from app.core.config import McpClientSettings
from app.core.telemetry import Span, span
from app.domain.agent import (
    MAX_OBSERVATION_BYTES,
    JsonObject,
    ToolError,
    ToolFailure,
    ToolResult,
    ToolSafety,
    ToolSpec,
)
from app.domain.grounded_answers import ProviderProtocolError
from app.mcp_server.contracts import (
    INPUT_MODELS,
    SEARCH,
    TICKET,
    RunbookOutput,
    SearchOutput,
    catalog,
    failure,
)

MAX_WIRE_BYTES = 16_384
DISCOVERY_SECONDS = 10
CALL_SECONDS = 40


def _catalog(raw: object) -> tuple[ToolSpec, ...]:
    if not isinstance(raw, dict) or set(raw) - {"tools", "nextCursor"}:
        raise ValueError
    entries = raw.get("tools")
    local = catalog()
    if raw.get("nextCursor") is not None or not isinstance(entries, list):
        raise ValueError
    if len(entries) != len(local):
        raise ValueError
    remote = {}
    for entry in entries:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str) or name in remote:
            raise ValueError
        remote[name] = entry
    specs = []
    for expected in local:
        entry = remote.get(expected.name)
        if entry is None:
            raise ValueError
        wire = expected.model_dump(by_alias=True, mode="json", exclude_none=True)
        for field in ("inputSchema", "outputSchema", "annotations"):
            value = entry.get(field)
            target = wire.get(field)
            if value is None and target is None:
                continue
            if (
                not isinstance(value, dict)
                or not isinstance(target, dict)
                or JsonObject.from_mapping(value) != JsonObject.from_mapping(target)
            ):
                raise ValueError
        specs.append(
            ToolSpec(
                expected.name,
                expected.description or "",
                JsonObject.from_mapping(expected.input_schema),
                ToolSafety.DESTRUCTIVE
                if expected.name == TICKET
                else ToolSafety.READ_ONLY,
            )
        )
    return tuple(specs)


def _result(name: str, raw: object) -> ToolResult:
    if (
        not isinstance(raw, dict)
        or set(raw) != {"structuredContent", "content", "isError"}
        or raw["content"] != []
        or type(raw["isError"]) is not bool
        or not isinstance(raw["structuredContent"], dict)
    ):
        raise ValueError
    content = raw["structuredContent"]
    observation = JsonObject.from_mapping(content)
    if raw["isError"]:
        code = content.get("error")
        if not isinstance(code, str):
            raise TypeError
        error = ToolError(code)
        expected = [failure(error, tool=name)]
        if error is ToolError.UNAVAILABLE:
            expected.append(failure(error, tool=name, reason="deadline_exceeded"))
        for candidate in expected:
            if candidate.observation == observation:
                return candidate
        raise ValueError
    if name == SEARCH:
        search = SearchOutput.model_validate(content)
        if (not search.matches and search.guidance is None) or (
            search.matches and "guidance" in content
        ):
            raise ValueError
    else:
        RunbookOutput.model_validate(content)
        if content["complete"] is not True:
            raise ValueError
    if len(observation.text.encode("utf-8")) > MAX_OBSERVATION_BYTES:
        return failure(ToolError.OBSERVATION_TOO_LARGE)
    return ToolResult(observation)


class _WireTransport(httpx2.AsyncBaseTransport):
    def __init__(
        self,
        endpoint: httpx2.URL,
        transport: httpx2.AsyncBaseTransport,
        run_io: RunIO,
        start_close: StartClose,
        trace_response_close: ResponseTrace,
    ) -> None:
        self.endpoint = endpoint
        self.transport = transport
        self.run_io = run_io
        self.start_close = start_close
        self.trace_response_close = trace_response_close
        self.specs: tuple[ToolSpec, ...] | None = None
        self.result: ToolResult | None = None
        self.arguments: tuple[str, JsonObject] | None = None
        self.call_span: Span | None = None
        self.correlation: tuple[str, str] | None = None
        self.notification_failed = False

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if request.url != self.endpoint or request.method != "POST":
            raise httpx2.RequestError("invalid_mcp_destination", request=request)
        outgoing = json.loads(request.content)
        method = outgoing.get("method")
        notification = "id" not in outgoing
        if notification and method != "notifications/initialized":
            raise httpx2.RequestError("unsupported_mcp_notification", request=request)
        try:
            if method == "tools/call":
                params = outgoing.get("params", {})
                arguments = params.get("arguments")
                if not isinstance(arguments, dict) or self.arguments != (
                    params.get("name"),
                    JsonObject.from_mapping(arguments),
                ):
                    raise ValueError
                if self.correlation is not None:
                    trace_id, parent_span_id = self.correlation
                    request.headers["X-Trace-Id"] = trace_id
                    request.headers["X-Parent-Span-Id"] = parent_span_id
            return await self.run_io(lambda: self._exchange(request, outgoing))
        except (
            TypeError,
            ValueError,
            RecursionError,
            ProviderProtocolError,
            OSError,
            httpx2.HTTPError,
            BrokenResourceError,
            ClosedResourceError,
        ):
            if notification:
                self.notification_failed = True
            raise httpx2.RequestError("mcp_transport_failed", request=request) from None

    async def _exchange(
        self, request: httpx2.Request, outgoing: dict
    ) -> httpx2.Response:
        request.extensions["trace"] = self.trace_response_close
        if outgoing.get("method") == "tools/call" and self.call_span is not None:
            self.call_span.tool_dispatched = True
        response = await self.transport.handle_async_request(request)
        try:
            return await self._validate(response, outgoing)
        except TypeError, ValueError, RecursionError, ProviderProtocolError:
            raise httpx2.RequestError("invalid_mcp_response", request=request) from None
        finally:
            self.start_close(response.aclose)

    async def _validate(
        self, response: httpx2.Response, outgoing: dict
    ) -> httpx2.Response:
        if "mcp-session-id" in response.headers:
            raise ValueError
        media = (
            response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        )
        if media == "text/event-stream":
            raise ValueError
        content = await read_bounded_body(response, MAX_WIRE_BYTES, owned_stream=True)
        if "id" not in outgoing:
            if response.status_code != 202 or content:
                raise ValueError
        else:
            if response.status_code != 200 or media != "application/json":
                raise ValueError
            envelope = json.loads(JsonObject(content.decode("utf-8")).text)
            if (
                envelope.get("jsonrpc") != "2.0"
                or type(envelope.get("id")) is not type(outgoing["id"])
                or envelope["id"] != outgoing["id"]
                or ("result" in envelope) == ("error" in envelope)
            ):
                raise ValueError
            if "result" in envelope:
                method = outgoing["method"]
                value = envelope["result"]
                if method == "initialize":
                    if (
                        not isinstance(value, dict)
                        or value.get("protocolVersion")
                        not in HANDSHAKE_PROTOCOL_VERSIONS
                    ):
                        raise ValueError
                elif method == "tools/list":
                    self.specs = _catalog(value)
                elif method == "tools/call":
                    self.result = _result(outgoing["params"]["name"], value)
        return httpx2.Response(
            response.status_code, headers=response.headers, content=content
        )

    async def aclose(self) -> None:
        await self.transport.aclose()


class McpToolExecutor:
    def __init__(self, session: ClientSession, wire: _WireTransport) -> None:
        self._session = session
        self._wire = wire
        self._specs: dict[str, ToolSpec] = {}

    async def list_tools(self) -> tuple[ToolSpec, ...]:
        if not self._specs:
            try:
                async with asyncio.timeout(DISCOVERY_SECONDS):
                    await self._session.initialize()
                    await self._session.list_tools()
            except MCPError, ValidationError, TimeoutError:
                raise ToolFailure("mcp_discovery_failed") from None
            if self._wire.specs is None or self._wire.notification_failed:
                raise ToolFailure("invalid_mcp_catalog")
            self._specs = {spec.name: spec for spec in self._wire.specs}
        return tuple(self._specs.values())

    def validate_arguments(self, tool_spec: ToolSpec, arguments: JsonObject) -> bool:
        if self._specs.get(tool_spec.name) != tool_spec:
            return False
        try:
            INPUT_MODELS[tool_spec.name].model_validate_json(arguments.text)
        except ValidationError:
            return False
        return True

    async def execute(self, tool_name: str, arguments: JsonObject) -> ToolResult:
        spec = self._specs.get(tool_name)
        if (
            spec is None
            or spec.safety is not ToolSafety.READ_ONLY
            or not self.validate_arguments(spec, arguments)
        ):
            raise ToolFailure("mcp_dispatch_refused")
        with span("tool.call") as trace:
            trace.tool_name = tool_name
            trace.tool_dispatched = False
            self._wire.result = None
            self._wire.arguments = (tool_name, arguments)
            self._wire.call_span = trace
            if trace.telemetry is not None:
                # The SDK request writer can run in a different task. Bind the
                # IDs to the same in-flight call as the validated arguments.
                self._wire.correlation = (trace.trace_id, trace.span_id)
            try:
                async with asyncio.timeout(CALL_SECONDS):
                    await self._session.call_tool(
                        tool_name,
                        json.loads(arguments.text),
                        read_timeout_seconds=CALL_SECONDS,
                    )
            except TimeoutError:
                trace.status = "timeout"
                raise ToolFailure("mcp_call_failed") from None
            except MCPError, ValidationError:
                raise ToolFailure("mcp_call_failed") from None
            finally:
                self._wire.arguments = None
                self._wire.correlation = None
                self._wire.call_span = None
            result = self._wire.result
            if result is None:
                raise ToolFailure("invalid_mcp_result")
            if result.error is not None:
                trace.status = "failed"
            return result


@asynccontextmanager
async def open_mcp_executor(
    settings: McpClientSettings,
    close: CloseResponse,
    *,
    transport: httpx2.AsyncBaseTransport | None = None,
    run_io: RunIO,
    start_close: StartClose,
    trace_response_close: ResponseTrace,
) -> AsyncIterator[McpToolExecutor]:
    getLogger("mcp").setLevel(CRITICAL + 1)
    getLogger("httpx2").setLevel(WARNING)
    getLogger("httpcore2").setLevel(WARNING)
    endpoint = httpx2.URL(f"http://127.0.0.1:{settings.port}/mcp")
    wire = _WireTransport(
        endpoint,
        transport or httpx2.AsyncHTTPTransport(retries=0, trust_env=False),
        run_io,
        start_close,
        trace_response_close,
    )
    client = httpx2.AsyncClient(
        transport=wire,
        headers={
            "Authorization": "Bearer " + settings.bearer_token.get_secret_value(),
            "Accept-Encoding": "identity",
        },
        trust_env=False,
        follow_redirects=False,
        max_redirects=0,
        timeout=httpx2.Timeout(connect=3, read=CALL_SECONDS, write=5, pool=2),
    )
    try:
        async with (
            streamable_http_client(
                str(endpoint),
                http_client=client,
                terminate_on_close=False,
                keep_open_on_network_error=True,
            ) as streams,
            ClientSession(
                *streams,
                read_timeout_seconds=DISCOVERY_SECONDS,
                validate_tool_results=False,
            ) as session,
        ):
            yield McpToolExecutor(session, wire)
    finally:
        await close(client.aclose)
