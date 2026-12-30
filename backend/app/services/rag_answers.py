import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from sys import exception
from typing import Protocol
from uuid import UUID

import httpx2

from app.adapters.admission import production_session
from app.adapters.embeddings import OllamaEmbeddingAdapter, make_embedding_http_client
from app.adapters.ollama import (
    OllamaRagAnswerGenerator,
    RagValidationCapture,
    capture_rag_event,
    make_llm_http_client,
    report_rag_capture_failure,
)
from app.adapters.request_execution import RequestExecutionController, RequestPolicy
from app.core.config import (
    load_embedding_settings,
    load_llm_settings,
    load_rag_document_scope,
    load_trace_settings,
)
from app.core.telemetry import current_span, is_local_endpoint
from app.database.retrieval import CandidateReader
from app.domain.grounded_answers import (
    AnswerInputTooLarge,
    GroundedAnswerError,
    ProviderRequestFailed,
)
from app.domain.rag_answers import RagAnswer, RagContext
from app.services.grounded_answers import AnswerControl, Progress, ProgressCallback
from app.services.rag_cache import RagCacheAccess
from app.services.retrieval import (
    HybridRetriever,
    RetrievalObserver,
    authorized_search_query,
)

logger = logging.getLogger(__name__)


class RagCapture(RagValidationCapture, Protocol):
    def started(
        self, deadline: float, policy: RequestPolicy, max_attempts: int, /
    ) -> None: ...

    def generation_limit(self, max_request_bytes: int, /) -> None: ...

    def finished(
        self,
        attempts: int,
        transport_retries: int,
        terminal: str,
        answer: RagAnswer | None,
        stopped: float,
        /,
    ) -> None: ...


@asynccontextmanager
async def _owned_client(
    client: httpx2.AsyncClient,
) -> AsyncIterator[httpx2.AsyncClient]:
    try:
        yield client
    finally:
        primary = exception()
        # If work was already cancelled, the next cancel ends the owner's
        # cleanup grace. Only shield a close that began before cancellation.
        owner = asyncio.current_task()
        unwinding = owner is not None and owner.cancelling() > 0
        close = asyncio.create_task(client.aclose(), name="rag-client-close")
        try:
            if unwinding:
                await close
            else:
                await asyncio.shield(close)
        except asyncio.CancelledError:
            if not close.done():
                try:
                    await asyncio.shield(close)
                except asyncio.CancelledError:
                    close.cancel()
                    await asyncio.gather(close, return_exceptions=True)
                except Exception:  # noqa: BLE001 - Preserve cancellation during cleanup.
                    logger.warning("rag_client_close_failed")
            elif not close.cancelled() and close.exception() is not None:
                logger.warning("rag_client_close_failed")
            raise
        except Exception:  # noqa: BLE001 - Classify cleanup failures at the owner.
            if primary is None:
                raise ProviderRequestFailed("client_cleanup_failed") from None
            logger.warning("rag_client_close_failed")


async def answer_question(
    *,
    question: str,
    service_name: str,
    document_ids: tuple[UUID, ...],
    on_progress: ProgressCallback,
    control: AnswerControl,
    embedding_transport: httpx2.AsyncBaseTransport | None = None,
    generation_transport: httpx2.AsyncBaseTransport | None = None,
    observe: RetrievalObserver | None = None,
    capture: RagCapture | None = None,
    cache_access: RagCacheAccess | None = None,
) -> RagAnswer:
    policy = RequestPolicy()
    session = control.session or production_session(load_trace_settings())
    execution = RequestExecutionController(
        policy, max_attempts=5, outstanding=3, session=session, output_limit=1536
    )
    bounds = capture

    def start(deadline: float) -> None:
        nonlocal bounds
        control.on_start(deadline)
        if bounds is not None and not capture_rag_event(
            bounds,
            "bounds",
            lambda observer: observer.started(deadline, policy, execution.max_attempts),
        ):
            bounds = None

    def finish(terminal: str, answer: RagAnswer | None = None) -> None:
        if capture is not None:
            stopped = asyncio.get_running_loop().time()
            capture_rag_event(
                capture,
                "terminal",
                lambda observer: observer.finished(
                    execution.attempts,
                    execution.transport_retries,
                    terminal,
                    answer,
                    stopped,
                ),
            )

    async def report(stage: Progress) -> None:
        execution.remaining()
        await on_progress(stage)
        execution.remaining()

    async def run() -> RagAnswer:
        await report(Progress.PREPARING)
        query = authorized_search_query(
            question=question,
            service_name=service_name,
            document_ids=document_ids,
            allowed_document_ids=load_rag_document_scope(),
        )
        await report(Progress.RETRIEVING)
        embedding_settings = load_embedding_settings()
        session.require_local(is_local_endpoint(embedding_settings.base_url))
        async with _owned_client(
            make_embedding_http_client(embedding_settings)
            if embedding_transport is None
            else make_embedding_http_client(
                embedding_settings, transport=embedding_transport
            )
        ) as client:
            retriever = HybridRetriever(
                embedder=OllamaEmbeddingAdapter(client=client, execution=execution),
                reader=CandidateReader(),
                observe=observe,
            )
            chunks = await retriever.retrieve(query=query)
            if capture is not None and retriever.capture_error:
                report_rag_capture_failure(capture, "retrieval")
        execution.remaining()
        if not chunks:
            return RagAnswer(
                answer="I cannot answer from the available evidence.",
                citations=(),
                insufficient_evidence=True,
                reasoning="No eligible indexed chunks were retrieved.",
                missing_information=("Relevant indexed evidence is needed.",),
            )

        settings = load_llm_settings()
        if bounds is not None:
            capture_rag_event(
                bounds,
                "bounds",
                lambda observer: observer.generation_limit(settings.max_request_bytes),
            )
        context = RagContext(question, ())
        for chunk in chunks:
            proposed = RagContext(question, (*context.chunks, chunk))
            if OllamaRagAnswerGenerator.fits(proposed, settings, policy):
                context = proposed
        execution.remaining()
        if not context.chunks:
            raise AnswerInputTooLarge("evidence_does_not_fit")

        cache_key = (
            cache_access.cache.key(query, context, settings, policy.max_output_tokens)
            if cache_access is not None
            else None
        )
        if cache_access is not None and cache_key is not None:
            root = current_span()
            if root is not None:
                root.cache_lookups = 1
            cached = cache_access.cache.lookup(cache_key)
            if cached is not None:
                try:
                    validated = OllamaRagAnswerGenerator.validate_cached(
                        cached, context
                    )
                except GroundedAnswerError:
                    cache_access.cache.discard(cache_key, cached)
                else:
                    cache_access.hit = True
                    return validated
            if root is not None:
                root.cache_misses = 1

        def remember(answer: RagAnswer) -> None:
            if cache_access is not None and cache_key is not None:
                cache_access.pending = (cache_key, answer)

        await report(Progress.GENERATING)
        async with _owned_client(
            make_llm_http_client(settings)
            if generation_transport is None
            else make_llm_http_client(settings, transport=generation_transport)
        ) as client:
            return await OllamaRagAnswerGenerator(
                settings=settings, client=client, execution=execution
            ).generate(
                context=context,
                capture=capture,
                on_cacheable=remember if cache_key is not None else None,
            )

    control.execution = execution
    try:
        answer = await execution.run(
            run, on_start=control.on_start if capture is None else start
        )
    except GroundedAnswerError as exc:
        finish(type(exc).__name__)
        raise
    except asyncio.CancelledError:
        finish("cancelled")
        raise
    else:
        finish("completed", answer)
        return answer
    finally:
        control.execution = None
