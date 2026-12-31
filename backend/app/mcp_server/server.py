import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from hmac import compare_digest

from anyio import move_on_after
from mcp import MCPError, types
from mcp.server.lowlevel import Server
from mcp.server.transport_security import TransportSecuritySettings
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.config import McpConfiguration
from app.core.telemetry import Telemetry, correlation_ids, span
from app.domain.agent import JsonObject, ToolError, ToolResult
from app.mcp_server.contracts import INPUT_MODELS, catalog, failure, wire_result
from app.mcp_server.tools import McpTools

HOST = "127.0.0.1"
PATH = "/mcp"
HEALTH_URI = "service://health-summary"
MAX_BODY_BYTES = 8192
WORK_SECONDS = 30
CLEANUP_SECONDS = 5
logger = logging.getLogger(__name__)


class _DeadlineExpired(Exception):
    pass


@asynccontextmanager
async def _work_deadline() -> AsyncIterator[None]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + WORK_SECONDS
    timeout = asyncio.timeout_at(deadline)
    try:
        async with timeout:
            yield
    except TimeoutError:
        if timeout.expired():
            raise _DeadlineExpired from None
        raise
    if loop.time() >= deadline:
        raise _DeadlineExpired


class _Admission:
    def __init__(self, app: ASGIApp, config: McpConfiguration) -> None:
        self._app = app
        self._host = f"{HOST}:{config.port}"
        self._origin = config.allowed_origin
        self._authorization = (
            b"Bearer " + config.bearer_token.get_secret_value().encode("ascii")
        )

    def _check(self, headers: Headers) -> int | None:
        auth = headers.getlist("authorization")
        if len(auth) != 1 or not compare_digest(
            auth[0].encode("latin-1"), self._authorization
        ):
            return 401
        if headers.getlist("host") != [self._host]:
            return 421
        origins = headers.getlist("origin")
        if origins and origins != [self._origin]:
            return 403
        if any(
            len(headers.getlist(name)) > 1
            for name in ("mcp-protocol-version", "content-type")
        ):
            return 400
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        if scope["path"] != PATH:
            await Response(status_code=404)(scope, receive, send)
            return
        headers = Headers(scope=scope)
        rejection = self._check(headers)
        if rejection is not None:
            challenge = {"WWW-Authenticate": "Bearer"} if rejection == 401 else None
            await Response(status_code=rejection, headers=challenge)(
                scope, receive, send
            )
            return
        if scope["method"] == "POST":
            lengths = headers.getlist("content-length")
            if lengths:
                size = lengths[0]
                if len(lengths) != 1 or not size.isascii() or not size.isdecimal():
                    await Response(status_code=400)(scope, receive, send)
                    return
                size = size.lstrip("0") or "0"
                if len(size) > 4 or int(size) > MAX_BODY_BYTES:
                    await Response(status_code=413)(scope, receive, send)
                    return
            body = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                if len(body) + len(chunk) > MAX_BODY_BYTES:
                    await Response(status_code=413)(scope, receive, send)
                    return
                body.extend(chunk)
                if not message.get("more_body", False):
                    break
            try:
                JsonObject(body.decode("utf-8"))
            except ValueError:
                await Response(status_code=400)(scope, receive, send)
                return

            original_receive = receive
            replay_body: bytes | None = bytes(body)

            async def replay() -> Message:
                nonlocal replay_body
                if replay_body is None:
                    return await original_receive()
                message: Message = {"type": "http.request", "body": replay_body}
                replay_body = None
                return message

            receive = replay
        await self._app(scope, receive, send)


def create_app(
    config: McpConfiguration, workflows: McpTools, *, telemetry: Telemetry | None = None
) -> ASGIApp:
    resource = types.Resource(
        uri=HEALTH_URI, name="health-summary", mime_type="application/json"
    )

    async def list_tools(_ctx, _params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=catalog())

    async def list_resources(_ctx, _params) -> types.ListResourcesResult:
        return types.ListResourcesResult(resources=[resource])

    async def read_resource(
        _ctx, params: types.ReadResourceRequestParams
    ) -> types.ReadResourceResult:
        try:
            async with _work_deadline():
                if str(params.uri) != HEALTH_URI:
                    raise MCPError(code=-32602, message="Use service://health-summary")
                return types.ReadResourceResult(
                    contents=[
                        types.TextResourceContents(
                            uri=HEALTH_URI,
                            mime_type="application/json",
                            text=JsonObject.from_mapping({"status": "ready"}).text,
                        )
                    ]
                )
        except _DeadlineExpired:
            raise MCPError(code=-32603, message="deadline_exceeded") from None

    async def call_tool(
        ctx, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        # The SDK carries the HTTP request admitted by _Admission, even when
        # dispatch happens in a different task from the ASGI request.
        request = ctx.request
        remote = None
        if telemetry is not None and isinstance(request, Request):
            remote = correlation_ids(
                request.headers.getlist("X-Trace-Id"),
                request.headers.getlist("X-Parent-Span-Id"),
            )
        trace_id, parent_span_id = remote or (None, None)
        with (
            span(
                "tool.execute",
                telemetry=telemetry,
                trace_id=trace_id,
                parent_span_id=parent_span_id,
                root=True,
            )
            if telemetry is not None
            else nullcontext()
        ) as trace:
            if trace is not None and params.name in INPUT_MODELS:
                trace.tool_name = params.name
            work: asyncio.Task[ToolResult] | None = None
            try:
                try:
                    async with _work_deadline():
                        arguments = JsonObject.from_mapping(params.arguments or {})
                        work = asyncio.create_task(
                            workflows.execute(params.name, arguments)
                        )
                        result = await asyncio.shield(work)
                        if trace is not None and result.error is not None:
                            trace.status = "failed"
                        return wire_result(result)
                except asyncio.CancelledError, _DeadlineExpired:
                    # The work timer has exited. Forward cancellation to the owned
                    # worker and let its asynchronous teardown use the separate grace.
                    if work is not None:
                        work.cancel()
                        # The directly awaited gather forwards grace expiry and drains
                        # the worker before the handler exits.
                        with move_on_after(CLEANUP_SECONDS, shield=True) as cleanup:
                            await asyncio.gather(work, return_exceptions=True)
                        if cleanup.cancel_called:
                            logger.warning("mcp_tool_cleanup_deadline_exceeded")
                    raise
            except _DeadlineExpired:
                if trace is not None:
                    trace.status = "timeout"
                return wire_result(
                    failure(
                        ToolError.UNAVAILABLE,
                        tool=params.name,
                        reason="deadline_exceeded",
                    )
                )
            except TimeoutError:
                if trace is not None:
                    trace.status = "timeout"
                return wire_result(failure(ToolError.UNAVAILABLE, tool=params.name))
            except Exception:  # noqa: BLE001 - Sanitize unexpected failures at the protocol boundary.
                logger.error("mcp_tool_internal_error")
                raise MCPError(code=-32603, message="Internal server error") from None

    server = Server(
        "Knowledge Minder",
        version="1",
        on_list_tools=list_tools,
        on_list_resources=list_resources,
        on_read_resource=read_resource,
        on_call_tool=call_tool,
    )
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[f"{HOST}:{config.port}"],
        allowed_origins=[config.allowed_origin]
        if config.allowed_origin is not None
        else [],
    )
    return _Admission(
        server.streamable_http_app(
            streamable_http_path=PATH,
            stateless_http=True,
            json_response=True,
            max_request_body_size=MAX_BODY_BYTES,
            transport_security=security,
        ),
        config,
    )
