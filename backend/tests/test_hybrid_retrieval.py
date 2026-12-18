import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest
from asyncpg.pgproto.pgproto import UUID as AsyncpgUUID  # type: ignore[import-untyped]

from app.database.retrieval import CandidateReader, ChunkCandidate
from app.domain.grounded_answers import (
    AnswerConfigurationInvalid,
    AnswerDeadlineExceeded,
    AnswerInputInvalid,
    ProviderProtocolError,
    ProviderRequestFailed,
    SourceRetrievalFailed,
)
from app.domain.retrieval import ACTIVE_PROFILE, RetrieverPort, SearchQuery
from app.services import retrieval
from app.services.retrieval import HybridRetriever, retrieve_chunks

DOC, OTHER, OUTSIDE = (UUID(int=i) for i in range(1, 4))
QUERY = SearchQuery("  question? ", "service", (DOC,), ACTIVE_PROFILE.profile_hash)
VECTOR = (1.0,) + (0.0,) * 1023


@pytest.mark.parametrize(
    "changes",
    [
        {"document_ids": ()},
        {"document_ids": (DOC,) * 7},
        {"document_ids": (DOC, "invalid")},
        {"document_ids": (OUTSIDE,)},
        {"document_ids": (DOC, OUTSIDE)},
        {"allowed_document_ids": frozenset()},
        {"service_name": "Invalid"},
        {"question": "é" * 193},
        {"limit": True},
    ],
)
def test_rejects_input_before_retrieval(changes):
    port = AsyncMock()
    options = {
        "question": QUERY.text,
        "service_name": QUERY.service_name,
        "document_ids": (DOC,),
        "allowed_document_ids": frozenset({DOC, OTHER}),
        "retriever": port,
    }
    with pytest.raises(AnswerInputInvalid):
        asyncio.run(retrieve_chunks(**(options | changes)))
    port.retrieve.assert_not_awaited()


def test_scope_deduplication_and_query_embedding():
    reader = Mock(read=AsyncMock(return_value=((), ())))
    embedder = Mock(embed=AsyncMock(return_value=(VECTOR,)))
    port: RetrieverPort = HybridRetriever(embedder=embedder, reader=reader)
    result = asyncio.run(
        retrieve_chunks(
            question=QUERY.text,
            service_name=QUERY.service_name,
            document_ids=(OTHER, DOC, OTHER) * 2,
            allowed_document_ids=frozenset({DOC, OTHER}),
            retriever=port,
        )
    )
    assert result == ()
    embedder.embed.assert_awaited_once_with(texts=(QUERY.text,), purpose="query")
    reader.read.assert_awaited_once_with(
        replace(QUERY, document_ids=(OTHER, DOC)), VECTOR
    )


def test_profile_mismatch_precedes_io():
    reader = Mock(read=AsyncMock())
    embedder = Mock(embed=AsyncMock())
    port = HybridRetriever(embedder=embedder, reader=reader)
    with pytest.raises(AnswerConfigurationInvalid):
        asyncio.run(port.retrieve(query=replace(QUERY, profile_hash="0" * 64)))
    embedder.embed.assert_not_awaited()
    reader.read.assert_not_awaited()


@pytest.mark.parametrize(
    "vectors",
    [
        None,
        (),
        (VECTOR, VECTOR),
        (VECTOR[:-1],),
        ((True,) + VECTOR[1:],),
        ((float("nan"),) + VECTOR[1:],),
        ((2.0,) + VECTOR[1:],),
        ((0.0,) * 1024,),
    ],
)
def test_malformed_embedding_precedes_database(vectors):
    reader = Mock(read=AsyncMock())
    embedder = Mock(embed=AsyncMock(return_value=vectors))
    with pytest.raises(ProviderProtocolError):
        asyncio.run(
            HybridRetriever(embedder=embedder, reader=reader).retrieve(query=QUERY)
        )
    reader.read.assert_not_awaited()


@pytest.mark.parametrize("error_type", [ProviderRequestFailed, AnswerDeadlineExceeded])
def test_provider_failure_propagates(error_type):
    reader = Mock(read=AsyncMock())
    error = error_type("example")
    embedder = Mock(embed=AsyncMock(side_effect=error))
    with pytest.raises(error_type) as caught:
        asyncio.run(
            HybridRetriever(embedder=embedder, reader=reader).retrieve(query=QUERY)
        )
    assert caught.value is error
    reader.read.assert_not_awaited()


def candidate(n):
    return ChunkCandidate(UUID(int=n), DOC, n, "header", "body")


def fused(semantic, lexical, *, limit=3):
    embedder = Mock(embed=AsyncMock(return_value=(VECTOR,)))
    reader = Mock(read=AsyncMock(return_value=(semantic, lexical)))
    retriever = HybridRetriever(embedder=embedder, reader=reader)
    return asyncio.run(retriever.retrieve(query=replace(QUERY, limit=limit)))


def test_rrf_overlap_uuid_tie_and_result_limit():
    a, b, c = map(candidate, (3, 2, 1))
    semantic = (a, b, c)
    lexical = (b, a)
    result = fused(semantic, lexical)
    assert [chunk.chunk_id for chunk in result] == [b.chunk_id, a.chunk_id, c.chunk_id]
    assert [chunk.score for chunk in result] == [1 / 61 + 1 / 62] * 2 + [1 / 63]
    assert fused(semantic, lexical, limit=1) == result[:1]


def test_rrf_best_rank_precedes_uuid_on_equal_score(monkeypatch):
    # At k=60 there are no distinct rank pairs within 20 with an equal sum.
    # k=0 makes ranks (3, 6) and (4, 4) tie at 0.5.
    monkeypatch.setattr(retrieval, "_RRF_K", 0)
    a, b, c, d, e, f = map(candidate, range(1, 7))
    result = fused((c, d, b, a), (c, d, e, a, f, b))
    assert [chunk.chunk_id for chunk in result] == [c.chunk_id, d.chunk_id, b.chunk_id]
    assert result[-1].score == 0.5


@pytest.mark.parametrize(
    "semantic,lexical", [((candidate(1),), ()), ((), (candidate(1),))]
)
def test_rrf_one_channel(semantic, lexical):
    result = fused(semantic, lexical)
    assert [(chunk.chunk_id, chunk.score) for chunk in result] == [
        (UUID(int=1), 1 / 61)
    ]


@pytest.mark.parametrize(
    ("invalid_field", "invalid_value"),
    [
        (None, None),
        ("id", str(UUID(int=4))),
        ("id", UUID(int=4).bytes),
        ("id", None),
        ("document_id", str(DOC)),
        ("document_id", DOC.bytes),
        ("document_id", None),
    ],
)
def test_candidate_reader_normalizes_driver_uuids(invalid_field, invalid_value):
    chunk_id = UUID(int=4)
    row = {
        "id": AsyncpgUUID(str(chunk_id)),
        "document_id": AsyncpgUUID(str(DOC)),
        "ordinal": 0,
        "context_header": "heading",
        "content": "body",
    }
    if invalid_field is not None:
        row[invalid_field] = invalid_value
    connection = Mock(fetch=AsyncMock(side_effect=[[row], [row]]))

    @asynccontextmanager
    async def transaction(**_options):
        yield

    @asynccontextmanager
    async def connect():
        yield connection

    connection.transaction = transaction
    retriever = HybridRetriever(
        embedder=Mock(embed=AsyncMock(return_value=(VECTOR,))),
        reader=CandidateReader(connect),
    )
    if invalid_field is not None:
        with pytest.raises(SourceRetrievalFailed, match="^invalid_hybrid_result$"):
            asyncio.run(retriever.retrieve(query=QUERY))
        return

    (chunk,) = asyncio.run(retriever.retrieve(query=QUERY))
    assert type(chunk.chunk_id) is UUID and chunk.chunk_id == chunk_id
    assert type(chunk.document_id) is UUID and chunk.document_id == DOC
    assert (chunk.ordinal, chunk.context_header, chunk.content) == (
        0,
        "heading",
        "body",
    )
    assert chunk.score == 2 / 61


@pytest.mark.parametrize(
    "failure", ["connect", "transaction", "lexical", "decode", "close"]
)
def test_database_failure_never_returns_partial_results(failure):
    row = {
        "id": UUID(int=4),
        "document_id": DOC,
        "ordinal": 0,
        "context_header": "",
        "content": "body",
    }
    connection = Mock()
    connection.fetch = AsyncMock(
        side_effect=[
            [row],
            OSError("private database data")
            if failure == "lexical"
            else ([{}] if failure == "decode" else []),
        ]
    )

    @asynccontextmanager
    async def transaction(**options):
        assert options == {"isolation": "repeatable_read", "readonly": True}
        if failure == "transaction":
            raise OSError("private database data")
        yield

    @asynccontextmanager
    async def connect():
        if failure == "connect":
            raise OSError("private database data")
        yield connection
        if failure == "close":
            raise SourceRetrievalFailed("source_close_failed")

    connection.transaction = transaction
    embedder = Mock(embed=AsyncMock(return_value=(VECTOR,)))
    retriever = HybridRetriever(embedder=embedder, reader=CandidateReader(connect))
    with pytest.raises(
        SourceRetrievalFailed,
        match="^(hybrid_read_failed|invalid_hybrid_result|source_close_failed)$",
    ):
        asyncio.run(retriever.retrieve(query=QUERY))
    assert connection.fetch.await_count == (
        0 if failure in {"connect", "transaction"} else 2
    )


def test_cancellation_stops_second_read_and_survives_cleanup_errors():
    async def verify():
        entered = asyncio.Event()
        closed = asyncio.Event()
        connection = Mock()

        async def fetch(*args):
            entered.set()
            await asyncio.Future()

        @asynccontextmanager
        async def transaction(**options):
            try:
                yield
            finally:
                raise OSError("rollback after termination")

        @asynccontextmanager
        async def connect():
            try:
                yield connection
            finally:
                closed.set()
                raise SourceRetrievalFailed("source_close_failed")

        connection.fetch = AsyncMock(side_effect=fetch)
        connection.transaction = transaction
        embedder = Mock(embed=AsyncMock(return_value=(VECTOR,)))
        retriever = HybridRetriever(embedder=embedder, reader=CandidateReader(connect))
        async with asyncio.timeout(5):
            task = asyncio.create_task(retriever.retrieve(query=QUERY))
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        connection.fetch.assert_awaited_once()
        connection.terminate.assert_called_once()
        assert closed.is_set()

    asyncio.run(verify())


def test_embedding_cancellation_propagates_without_database_access():
    async def verify():
        entered = asyncio.Event()
        released = asyncio.Event()

        async def embed(**kwargs):
            try:
                entered.set()
                await asyncio.Future()
            finally:
                released.set()

        reader = Mock(read=AsyncMock())
        retriever = HybridRetriever(embedder=Mock(embed=embed), reader=reader)
        async with asyncio.timeout(5):
            task = asyncio.create_task(retriever.retrieve(query=QUERY))
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert released.is_set()
        reader.read.assert_not_awaited()

    asyncio.run(verify())
