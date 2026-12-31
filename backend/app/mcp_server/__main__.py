import logging
from collections.abc import Callable

import httpx2
import uvicorn

from app.adapters.admission import production_session
from app.adapters.embeddings import OllamaEmbeddingAdapter, make_embedding_http_client
from app.adapters.request_execution import RequestExecutionController, RequestPolicy
from app.core.config import (
    load_embedding_settings,
    load_mcp_configuration,
    load_trace_settings,
)
from app.core.telemetry import Telemetry, is_local_endpoint
from app.database.retrieval import CandidateReader, RunbookReader
from app.domain.grounded_answers import AnswerConfigurationInvalid
from app.domain.retrieval import RetrievedChunk, SearchQuery
from app.mcp_server.server import HOST, create_app
from app.mcp_server.tools import McpTools
from app.services.rag_answers import _owned_client
from app.services.retrieval import HybridRetriever


class _IncidentRetriever:
    def __init__(
        self, transport: Callable[[], httpx2.AsyncBaseTransport] | None = None
    ) -> None:
        self._transport = transport

    async def retrieve(self, *, query: SearchQuery) -> tuple[RetrievedChunk, ...]:
        execution = RequestExecutionController(
            RequestPolicy(), max_attempts=5, outstanding=3
        )

        async def run() -> tuple[RetrievedChunk, ...]:
            settings = load_embedding_settings()
            production_session(load_trace_settings()).require_local(
                is_local_endpoint(settings.base_url)
            )
            async with _owned_client(
                make_embedding_http_client(settings)
                if self._transport is None
                else make_embedding_http_client(settings, transport=self._transport())
            ) as client:
                return await HybridRetriever(
                    embedder=OllamaEmbeddingAdapter(client=client, execution=execution),
                    reader=CandidateReader(),
                ).retrieve(query=query)

        return await execution.run(run)


def main() -> None:
    # SDK diagnostics may include request parameters or exception details.
    logging.getLogger("mcp").setLevel(logging.CRITICAL + 1)
    logging.getLogger("pydantic_settings").setLevel(logging.WARNING)
    for name in ("httpx2", "httpcore2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        config = load_mcp_configuration()
        trace_settings = load_trace_settings()
    except AnswerConfigurationInvalid:
        raise SystemExit("invalid_mcp_configuration") from None
    telemetry = Telemetry(trace_settings)
    try:
        app = create_app(
            config,
            McpTools(config, _IncidentRetriever(), RunbookReader().read),
            telemetry=telemetry,
        )
        uvicorn.run(
            app,
            host=HOST,
            port=config.port,
            proxy_headers=False,
            access_log=False,
            log_level="info",
            lifespan="on",
            timeout_graceful_shutdown=35,
            ws="none",
        )
    finally:
        telemetry.close()


if __name__ == "__main__":
    main()
