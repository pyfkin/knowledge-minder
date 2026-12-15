import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

import asyncpg  # type: ignore[import-untyped]
from pydantic_settings import SettingsError

from app.core.config import DatabaseSettings
from app.domain.grounded_answers import (
    DocumentExcerpt,
    SourceOffer,
    SourceRetrievalFailed,
)

logger = logging.getLogger(__name__)
CONNECTION_TIMEOUT = 10


@asynccontextmanager
async def document_connection(
    settings: DatabaseSettings,
    *,
    require_close: bool = False,
) -> AsyncIterator[asyncpg.Connection]:
    connection = await asyncpg.connect(
        host="127.0.0.1",
        port=settings.port,
        database=settings.db,
        user=settings.user,
        password=settings.password.get_secret_value(),
        timeout=CONNECTION_TIMEOUT,
    )
    try:
        yield connection
    finally:
        try:
            await connection.close(timeout=CONNECTION_TIMEOUT)
        except Exception:  # noqa: BLE001 - asyncpg aborts a failed close.
            if require_close:
                raise SourceRetrievalFailed("source_close_failed") from None
            logger.warning("Could not close the document database connection.")


async def insert_document(
    settings: DatabaseSettings, title: str, content: str, source_url: str | None
) -> dict[str, object]:
    async with document_connection(settings) as connection:
        record = await connection.fetchrow(
            """
            INSERT INTO documents (title, content, source_url)
            VALUES ($1, $2, $3)
            RETURNING id, title, content, source_url, created_at, updated_at
            """,
            title,
            content,
            source_url,
        )
    return dict(record)


async def select_document(
    settings: DatabaseSettings, document_id: UUID
) -> dict[str, object] | None:
    async with document_connection(settings) as connection:
        record = await connection.fetchrow(
            """
            SELECT id, title, content, source_url, created_at, updated_at
            FROM documents
            WHERE id = $1
            """,
            document_id,
        )
    return None if record is None else dict(record)


@asynccontextmanager
async def _source_connection() -> AsyncIterator[asyncpg.Connection]:
    try:
        async with document_connection(
            DatabaseSettings(), require_close=True
        ) as connection:
            try:
                yield connection
            except asyncio.CancelledError:
                # Do not wait for a graceful protocol shutdown after deadline expiry.
                connection.terminate()
                raise
    except (
        asyncpg.PostgresError,
        asyncpg.InterfaceError,
        asyncpg.InternalClientError,
        OSError,
        ValueError,
        SettingsError,
    ):
        raise SourceRetrievalFailed("source_read_failed") from None


async def select_document_excerpt(
    document_id: UUID, limit: int
) -> DocumentExcerpt | None:
    if limit not in (512, 1024):
        raise ValueError("invalid_excerpt_limit")
    async with _source_connection() as connection:
        row = await connection.fetchrow(
            "SELECT id, left(content, $2) AS excerpt FROM documents WHERE id = $1",
            document_id,
            limit,
        )
    return None if row is None else DocumentExcerpt(row["id"], row["excerpt"])


async def select_source_offers(
    document_ids: tuple[UUID, ...],
) -> tuple[SourceOffer, ...]:
    if not document_ids:
        return ()
    if len(document_ids) > 5:
        raise ValueError("too_many_offers")
    async with _source_connection() as connection:
        rows = await connection.fetch(
            """
            SELECT id, left(title, 128) AS title
            FROM documents
            WHERE id = ANY($1::uuid[])
            ORDER BY array_position($1::uuid[], id)
            """,
            document_ids,
        )
    return tuple(SourceOffer(row["id"], row["title"]) for row in rows)
