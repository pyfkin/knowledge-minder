import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from sys import exception
from uuid import UUID

import httpx2

from app.adapters.embeddings import OllamaEmbeddingAdapter, make_embedding_http_client
from app.adapters.ollama import OllamaRagAnswerGenerator, make_llm_http_client
from app.adapters.request_execution import RequestExecutionController, RequestPolicy
from app.core.config import (
    load_embedding_settings,
    load_llm_settings,
    load_rag_document_scope,
)
from app.database.retrieval import CandidateReader
from app.domain.grounded_answers import AnswerInputTooLarge, ProviderRequestFailed
from app.domain.rag_answers import RagAnswer, RagContext
from app.services.grounded_answers import AnswerControl, Progress, ProgressCallback
from app.services.retrieval import HybridRetriever, authorized_search_query

logger = logging.getLogger(__name__)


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
) -> RagAnswer:
    policy = RequestPolicy()
    execution = RequestExecutionController(policy, max_attempts=5, outstanding=3)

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
        async with _owned_client(
            make_embedding_http_client(load_embedding_settings())
        ) as client:
            chunks = await HybridRetriever(
                embedder=OllamaEmbeddingAdapter(client=client, execution=execution),
                reader=CandidateReader(),
            ).retrieve(query=query)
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
        context = RagContext(question, ())
        for chunk in chunks:
            proposed = RagContext(question, (*context.chunks, chunk))
            if OllamaRagAnswerGenerator.fits(proposed, settings, policy):
                context = proposed
        execution.remaining()
        if not context.chunks:
            raise AnswerInputTooLarge("evidence_does_not_fit")

        await report(Progress.GENERATING)
        async with _owned_client(make_llm_http_client(settings)) as client:
            return await OllamaRagAnswerGenerator(
                settings=settings, client=client, execution=execution
            ).generate(context=context)

    control.execution = execution
    try:
        return await execution.run(run, on_start=control.on_start)
    finally:
        control.execution = None
