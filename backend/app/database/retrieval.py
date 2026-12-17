import asyncio
import json
from dataclasses import dataclass
from uuid import UUID

from pydantic_settings import SettingsError

from app.core.config import DatabaseSettings
from app.database.documents import document_connection
from app.database.indexes import DATABASE_FAILURES, ConnectionFactory
from app.domain.grounded_answers import SourceRetrievalFailed
from app.domain.retrieval import SearchQuery

_CANDIDATE_LIMIT = 20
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
                except asyncio.CancelledError as error:
                    if cancellation is None:
                        cancellation = error
                        connection.terminate()
                    raise
        except (
            *DATABASE_FAILURES,
            ValueError,
            SettingsError,
            SourceRetrievalFailed,
        ) as error:
            # Transaction and connection cleanup can fail after cancellation.
            if cancellation is not None:
                raise cancellation from None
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
    return ChunkCandidate(
        row["id"],
        row["document_id"],
        row["ordinal"],
        row["context_header"],
        row["content"],
    )
