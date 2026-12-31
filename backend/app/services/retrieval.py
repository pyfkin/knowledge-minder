import math
from collections.abc import Callable
from dataclasses import replace
from uuid import UUID

from app.core.guardrails import blocks_instruction, search_text
from app.core.telemetry import span
from app.database.retrieval import CandidateReader, Candidates, ChunkCandidate
from app.domain.grounded_answers import (
    AnswerConfigurationInvalid,
    AnswerInputInvalid,
    ProviderProtocolError,
    SourceRetrievalFailed,
)
from app.domain.retrieval import (
    ACTIVE_PROFILE,
    EmbeddingPort,
    RetrievedChunk,
    RetrieverPort,
    SearchQuery,
)

_RRF_K = 60

type RetrievalObserver = Callable[
    [
        SearchQuery,
        Candidates,
        Candidates,
        tuple[RetrievedChunk, ...],
        tuple[RetrievedChunk, ...],
    ],
    None,
]


async def retrieve_chunks(
    *,
    question: str,
    service_name: str,
    document_ids: tuple[UUID, ...],
    allowed_document_ids: frozenset[UUID],
    retriever: RetrieverPort,
    limit: int = 3,
) -> tuple[RetrievedChunk, ...]:
    query = authorized_search_query(
        question=question,
        service_name=service_name,
        document_ids=document_ids,
        allowed_document_ids=allowed_document_ids,
        limit=limit,
    )
    return await retriever.retrieve(query=query)


def authorized_search_query(
    *,
    question: str,
    service_name: str,
    document_ids: tuple[UUID, ...],
    allowed_document_ids: frozenset[UUID],
    limit: int = 3,
) -> SearchQuery:
    if (
        type(document_ids) is not tuple
        or not 1 <= len(document_ids) <= 6
        or any(type(document_id) is not UUID for document_id in document_ids)
    ):
        raise AnswerInputInvalid("invalid_scope")
    if any(document_id not in allowed_document_ids for document_id in document_ids):
        raise AnswerInputInvalid("source_not_allowed")

    try:
        query = SearchQuery(
            text=question,
            service_name=service_name,
            document_ids=tuple(dict.fromkeys(document_ids)),
            profile_hash=ACTIVE_PROFILE.profile_hash,
            limit=limit,
        )
    except ValueError:
        raise AnswerInputInvalid("invalid_search_query") from None
    if blocks_instruction(question):
        raise AnswerInputInvalid("direct_instruction")
    safe_text = search_text(question)
    if safe_text == question:
        return query
    if not any(character.isalnum() for character in safe_text):
        raise AnswerInputInvalid("no_searchable_text")
    return replace(query, text=safe_text)


class HybridRetriever:
    def __init__(
        self,
        *,
        embedder: EmbeddingPort,
        reader: CandidateReader,
        observe: RetrievalObserver | None = None,
    ) -> None:
        self._embedder = embedder
        self._reader = reader
        self._observe = observe
        self.capture_error: str | None = None

    async def retrieve(self, *, query: SearchQuery) -> tuple[RetrievedChunk, ...]:
        with span("retrieval.hybrid") as trace:
            trace.top_k = query.limit
            chunks = await self._retrieve(query)
            trace.hits = len(chunks)
            return chunks

    async def _retrieve(self, query: SearchQuery) -> tuple[RetrievedChunk, ...]:
        if query.profile_hash != ACTIVE_PROFILE.profile_hash:
            raise AnswerConfigurationInvalid("incompatible_retrieval_profile")

        vectors = await self._embedder.embed(texts=(query.text,), purpose="query")
        if type(vectors) is not tuple or len(vectors) != 1:
            raise ProviderProtocolError("invalid_embedding_count")
        vector = vectors[0]
        if (
            type(vector) is not tuple
            or len(vector) != ACTIVE_PROFILE.dimensions
            or any(
                type(value) is not float or not math.isfinite(value) for value in vector
            )
            or not 0.999 <= math.hypot(*vector) <= 1.001
        ):
            raise ProviderProtocolError("invalid_embedding")

        semantic, lexical = await self._reader.read(query, vector)
        fused: dict[UUID, tuple[ChunkCandidate, float, int]] = {}
        for channel in (semantic, lexical):
            for rank, chunk in enumerate(channel, start=1):
                contribution = 1 / (_RRF_K + rank)
                previous = fused.get(chunk.chunk_id)
                if previous is None:
                    fused[chunk.chunk_id] = (chunk, contribution, rank)
                else:
                    first, score, best_rank = previous
                    fused[chunk.chunk_id] = (
                        first,
                        score + contribution,
                        min(best_rank, rank),
                    )

        try:
            ranked = sorted(
                fused.values(),
                key=lambda entry: (-entry[1], entry[2], entry[0].chunk_id),
            )
            ranking = tuple(
                RetrievedChunk(
                    chunk.chunk_id,
                    chunk.document_id,
                    chunk.ordinal,
                    chunk.context_header,
                    chunk.content,
                    score,
                )
                for chunk, score, _ in ranked
            )
            served = ranking[: query.limit]
        except TypeError, ValueError:
            raise SourceRetrievalFailed("invalid_hybrid_result") from None

        if self._observe is not None:
            try:
                self._observe(query, semantic, lexical, ranking, served)
            except Exception:  # noqa: BLE001 - Isolate optional observer failures only.
                self.capture_error = "capture_failed"
                self._observe = None
        return served
