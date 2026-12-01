import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

import asyncpg  # type: ignore[import-untyped]

from app.core.config import DatabaseSettings

logger = logging.getLogger(__name__)
CONNECTION_TIMEOUT = 10


@asynccontextmanager
async def document_connection(
    settings: DatabaseSettings,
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
