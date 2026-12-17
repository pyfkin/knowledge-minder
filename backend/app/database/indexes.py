from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from uuid import UUID

import asyncpg  # type: ignore[import-untyped]

from app.domain.retrieval import ACTIVE_PROFILE

type ConnectionFactory = Callable[[], AbstractAsyncContextManager[asyncpg.Connection]]


class IndexingError(Exception):
    """A fixed indexing failure code suitable for operator diagnostics."""


@dataclass(frozen=True)
class IndexIdentity:
    content_hash: str
    profile_hash: str
    fingerprint: str


@dataclass(frozen=True)
class IndexState:
    identity: IndexIdentity
    chunk_count: int
    complete: bool


@dataclass(frozen=True)
class IndexSource:
    title: str
    content: str
    index: IndexState | None


@dataclass(frozen=True)
class IndexChunk:
    header: str
    body: str
    content_hash: str
    embedding: tuple[float, ...]


_INDEX_STATE = """
SELECT i.content_hash, i.profile_hash, i.index_fingerprint, i.chunk_count,
       c.actual_count = i.chunk_count AND c.first = 0
           AND c.last = i.chunk_count - 1 AS complete
FROM document_indexes AS i
CROSS JOIN LATERAL (
    SELECT count(*) AS actual_count, min(ordinal) AS first, max(ordinal) AS last
    FROM document_chunks
    WHERE document_id = i.document_id
) AS c
WHERE i.document_id = $1
"""

DATABASE_FAILURES = (
    asyncpg.PostgresError,
    asyncpg.InterfaceError,
    asyncpg.InternalClientError,
    OSError,
)


async def _index_state(
    connection: asyncpg.Connection, document_id: UUID
) -> IndexState | None:
    row = await connection.fetchrow(_INDEX_STATE, document_id)
    if row is None:
        return None
    return IndexState(
        IndexIdentity(
            row["content_hash"], row["profile_hash"], row["index_fingerprint"]
        ),
        row["chunk_count"],
        row["complete"] is True,
    )


class IndexRepository:
    def __init__(self, connect: ConnectionFactory) -> None:
        self._connect = connect

    async def document_ids(self) -> tuple[UUID, ...]:
        try:
            async with self._connect() as connection:
                rows = await connection.fetch("SELECT id FROM documents ORDER BY id")
        except DATABASE_FAILURES:
            raise IndexingError("document_enumeration_failed") from None
        return tuple(row["id"] for row in rows)

    async def read(self, document_id: UUID) -> IndexSource:
        try:
            async with (
                self._connect() as connection,
                connection.transaction(isolation="repeatable_read", readonly=True),
            ):
                source = await connection.fetchrow(
                    "SELECT title, content FROM documents WHERE id = $1",
                    document_id,
                )
                if source is None:
                    raise IndexingError("document_missing")
                state = await _index_state(connection, document_id)
        except DATABASE_FAILURES:
            raise IndexingError("document_read_failed") from None
        return IndexSource(source["title"], source["content"], state)

    async def publish(
        self,
        document_id: UUID,
        source: IndexSource,
        identity: IndexIdentity,
        chunks: tuple[IndexChunk, ...],
    ) -> bool:
        try:
            async with (
                self._connect() as connection,
                connection.transaction(isolation="read_committed"),
            ):
                current = await connection.fetchrow(
                    "SELECT title, content FROM documents WHERE id = $1 FOR UPDATE",
                    document_id,
                )
                if current is None:
                    raise IndexingError("document_missing")
                if (current["title"], current["content"]) != (
                    source.title,
                    source.content,
                ):
                    raise IndexingError("document_changed")
                if identity.profile_hash != ACTIVE_PROFILE.profile_hash:
                    raise IndexingError("profile_changed")
                existing = await _index_state(connection, document_id)
                if existing and existing.complete and existing.identity == identity:
                    return False
                await connection.execute(
                    "DELETE FROM document_indexes WHERE document_id = $1",
                    document_id,
                )
                await connection.execute(
                    """
                    INSERT INTO document_indexes
                        (document_id, content_hash, profile_hash, index_fingerprint, chunk_count)
                    VALUES ($1, $2, $3, $4, $5)
                    """,
                    document_id,
                    identity.content_hash,
                    identity.profile_hash,
                    identity.fingerprint,
                    len(chunks),
                )
                await connection.executemany(
                    """
                    INSERT INTO document_chunks
                        (document_id, ordinal, context_header, content, content_hash, embedding)
                    VALUES ($1, $2, $3, $4, $5, $6::text::km_extensions.vector)
                    """,
                    (
                        (
                            document_id,
                            ordinal,
                            chunk.header,
                            chunk.body,
                            chunk.content_hash,
                            f"[{','.join(map(str, chunk.embedding))}]",
                        )
                        for ordinal, chunk in enumerate(chunks)
                    ),
                )
                expected = IndexState(identity, len(chunks), True)
                if await _index_state(connection, document_id) != expected:
                    raise IndexingError("incomplete_publication")
        except DATABASE_FAILURES:
            raise IndexingError("publication_failed") from None
        return True
