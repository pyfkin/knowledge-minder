import asyncio
import json
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from pydantic_settings import SettingsError

from app.core.config import DatabaseSettings
from app.database.documents import document_connection
from app.database.indexes import DATABASE_FAILURES, ConnectionFactory
from app.domain.agent import MAX_OBSERVATION_BYTES
from app.domain.grounded_answers import SourceRetrievalFailed
from app.domain.retrieval import ACTIVE_PROFILE, SearchQuery

_CANDIDATE_LIMIT = 20
_READ_FAILURES = (*DATABASE_FAILURES, ValueError, SettingsError, SourceRetrievalFailed)
_SCOPED_CHUNKS = """
SELECT c.id, c.document_id, c.ordinal, c.context_header, c.content
FROM document_chunks AS c
JOIN document_indexes AS i ON i.document_id = c.document_id
JOIN documents AS d ON d.id = i.document_id
WHERE c.document_id = ANY($1::uuid[])
  AND d.service_name = $2
  AND i.profile_hash = $3
"""
_SEMANTIC = (
    _SCOPED_CHUNKS
    + """
ORDER BY c.embedding OPERATOR(km_extensions.<=>) $4::text::km_extensions.vector,
         c.id
LIMIT $5
"""
)
_LEXICAL = (
    _SCOPED_CHUNKS
    + """
  AND c.search_vector @@ plainto_tsquery('pg_catalog.simple'::regconfig, $4)
ORDER BY ts_rank_cd(
    c.search_vector, plainto_tsquery('pg_catalog.simple'::regconfig, $4)
) DESC, c.id
LIMIT $5
"""
)


@dataclass(frozen=True)
class ChunkCandidate:
    chunk_id: UUID
    document_id: UUID
    ordinal: int
    context_header: str
    content: str


type Candidates = tuple[ChunkCandidate, ...]


def _document_connection():
    return document_connection(DatabaseSettings(), require_close=True)


class CandidateReader:
    """Read both ranked channels on an owned connection from the supplied factory."""

    def __init__(self, connect: ConnectionFactory = _document_connection) -> None:
        self._connect = connect

    async def read(
        self, query: SearchQuery, embedding: tuple[float, ...]
    ) -> tuple[Candidates, Candidates]:
        scope = (query.document_ids, query.service_name, query.profile_hash)
        vector = json.dumps(embedding, separators=(",", ":"), allow_nan=False)
        cancellation: asyncio.CancelledError | None = None
        primary: SourceRetrievalFailed | None = None
        task = asyncio.current_task()
        cancellations = task.cancelling() if task is not None else 0
        try:
            async with self._connect() as connection:
                try:
                    async with connection.transaction(
                        isolation="repeatable_read", readonly=True
                    ):
                        try:
                            semantic = await connection.fetch(
                                _SEMANTIC, *scope, vector, _CANDIDATE_LIMIT
                            )
                            lexical = await connection.fetch(
                                _LEXICAL, *scope, query.text, _CANDIDATE_LIMIT
                            )
                        except asyncio.CancelledError as error:
                            cancellation = error
                            # Abort without waiting for a rollback round trip.
                            connection.terminate()
                            raise
                        except _READ_FAILURES as error:
                            primary = (
                                error
                                if isinstance(error, SourceRetrievalFailed)
                                else SourceRetrievalFailed("hybrid_read_failed")
                            )
                            raise primary from None
                except asyncio.CancelledError as error:
                    if cancellation is None:
                        cancellation = error
                        connection.terminate()
                    raise
        except _READ_FAILURES as error:
            # Transaction and connection cleanup can fail after cancellation.
            if cancellation is not None:
                raise cancellation from None
            if task is not None and task.cancelling() > cancellations:
                raise asyncio.CancelledError from None
            if primary is not None:
                raise primary from None
            if isinstance(error, SourceRetrievalFailed):
                raise
            raise SourceRetrievalFailed("hybrid_read_failed") from None

        try:
            return (
                tuple(map(_decode_candidate, semantic)),
                tuple(map(_decode_candidate, lexical)),
            )
        except KeyError, IndexError, TypeError, ValueError:
            raise SourceRetrievalFailed("invalid_hybrid_result") from None


def _decode_candidate(row) -> ChunkCandidate:
    chunk_id, document_id = row["id"], row["document_id"]
    if not isinstance(chunk_id, UUID) or not isinstance(document_id, UUID):
        raise TypeError("invalid_candidate_id")
    return ChunkCandidate(
        UUID(bytes=chunk_id.bytes),
        UUID(bytes=document_id.bytes),
        row["ordinal"],
        row["context_header"],
        row["content"],
    )


# The status row survives the LEFT JOIN while oversized or incomplete bodies
# stay in PostgreSQL. All checks and the ordered read share one statement snapshot.
_RUNBOOK = """
WITH scoped AS (
    SELECT i.document_id, i.chunk_count
    FROM document_indexes AS i
    JOIN documents AS d ON d.id = i.document_id
    WHERE d.id = $1 AND d.service_name = $2 AND i.profile_hash = $3
), status AS (
    SELECT s.document_id,
           CASE
             WHEN s.chunk_count <= 0 OR count(c.id) <> s.chunk_count
                  OR min(c.ordinal) <> 0 OR max(c.ordinal) <> s.chunk_count - 1
               THEN 'unavailable'
             WHEN sum(octet_length(c.context_header) + octet_length(c.content)) > $4
               THEN 'oversized'
             ELSE 'complete'
           END AS state
    FROM scoped AS s
    LEFT JOIN document_chunks AS c ON c.document_id = s.document_id
    GROUP BY s.document_id, s.chunk_count
)
SELECT s.state, c.id, c.document_id, c.ordinal, c.context_header, c.content
FROM status AS s
LEFT JOIN document_chunks AS c
  ON s.state = 'complete' AND c.document_id = s.document_id
ORDER BY c.ordinal
"""


class RunbookReader:
    def __init__(self, connect: ConnectionFactory = _document_connection) -> None:
        self._connect = connect

    async def read(
        self, document_id: UUID, service_name: str
    ) -> Candidates | Literal["oversized"] | None:
        task = asyncio.current_task()
        cancellations = task.cancelling() if task is not None else 0
        try:
            async with self._connect() as connection:
                try:
                    rows = await connection.fetch(
                        _RUNBOOK,
                        document_id,
                        service_name,
                        ACTIVE_PROFILE.profile_hash,
                        MAX_OBSERVATION_BYTES,
                    )
                except asyncio.CancelledError:
                    connection.terminate()
                    raise
        except _READ_FAILURES:
            if task is not None and task.cancelling() > cancellations:
                raise asyncio.CancelledError from None
            raise SourceRetrievalFailed("runbook_read_failed") from None
        if not rows or rows[0]["state"] == "unavailable":
            return None
        if rows[0]["state"] == "oversized":
            return "oversized"
        return tuple(map(_decode_candidate, rows))
