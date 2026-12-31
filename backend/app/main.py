from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.adapters.admission import production_session
from app.core.config import load_trace_settings
from app.core.telemetry import Telemetry, new_trace_id, span
from app.domain.grounded_answers import AnswerConfigurationInvalid
from app.routers.answers import router as answers_router
from app.routers.documents import router as documents_router
from app.routers.health import router as health_router
from app.services.rag_cache import ExactRagCache


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = load_trace_settings()
    try:
        app.state.provider_session = production_session(settings)
    except AnswerConfigurationInvalid:
        # Answer composition will report the budget configuration error.
        app.state.provider_session = None
    app.state.rag_cache = ExactRagCache(settings.tenant_id)
    telemetry = Telemetry(settings)
    app.state.telemetry = telemetry
    try:
        yield
    finally:
        app.state.telemetry = None
        app.state.rag_cache = None
        app.state.provider_session = None
        await telemetry.aclose()


class TraceResponses:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        trace_id = new_trace_id()
        status = 200

        async def correlate(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = [
                    (key, value)
                    for key, value in message.get("headers", ())
                    if key.lower() != b"x-trace-id"
                ]
                headers.append((b"x-trace-id", trace_id.encode("ascii")))
                message = {**message, "headers": headers}
            await send(message)

        name = None
        if scope["method"] == "POST":
            path = scope["path"]
            if path == "/api/v1/answers":
                name = "grounded.answer"
            elif path == "/api/v2/answers":
                name = "rag.answer"
        if name is None:
            await self.app(scope, receive, correlate)
            return

        telemetry = getattr(scope["app"].state, "telemetry", None)
        with span(name, telemetry=telemetry, trace_id=trace_id) as root:
            await self.app(scope, receive, correlate)
            if status >= 500:
                root.status = "failed"
            elif status >= 400:
                root.status = "rejected"
            elif root.status is None:
                root.status = "delivery_interrupted"


app = FastAPI(title="Knowledge Minder", lifespan=lifespan)
app.add_middleware(TraceResponses)
app.include_router(health_router)
app.include_router(documents_router)
app.include_router(answers_router)
