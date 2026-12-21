import asyncio
from contextlib import asynccontextmanager
from uuid import uuid4

import pytest
from test_hybrid_retrieval_postgres import PROFILE, VECTOR, indexed_document
from test_migrations import isolated_schema

from app.database.migrate import MIGRATIONS_DIR, apply_migrations
from app.database.retrieval import RunbookReader

pytestmark = pytest.mark.postgres


def test_indexed_runbook_scope_completeness_and_invalidation(
    postgres_dsn, connect_to_test_database
):
    async def verify():
        async with (
            connect_to_test_database(postgres_dsn) as owner,
            isolated_schema(owner),
        ):
            await apply_migrations(owner, MIGRATIONS_DIR)

            @asynccontextmanager
            async def connect():
                yield owner

            reader = RunbookReader(connect)
            first, second = uuid4(), uuid4()
            runbook = await indexed_document(
                owner,
                "atlas",
                PROFILE,
                [
                    (first, "Recovery", "first", VECTOR),
                    (second, "Recovery", "second", VECTOR),
                ],
            )
            await indexed_document(
                owner, "atlas", PROFILE, [(uuid4(), "", "competing", VECTOR)]
            )
            other = await indexed_document(
                owner, "other", PROFILE, [(uuid4(), "", "private", VECTOR)]
            )
            old = await indexed_document(
                owner, "atlas", "0" * 64, [(uuid4(), "", "old", VECTOR)]
            )
            for requested in (other, old, uuid4()):
                assert await reader.read(requested, "atlas") is None
            assert await reader.read(runbook, "other") is None
            rows = await reader.read(runbook, "atlas")
            assert isinstance(rows, tuple)
            assert [
                (r.chunk_id, r.document_id, r.ordinal, r.content) for r in rows
            ] == [(first, runbook, 0, "first"), (second, runbook, 1, "second")]
            await owner.execute(
                "UPDATE document_indexes SET chunk_count = 3 WHERE document_id = $1",
                runbook,
            )
            assert await reader.read(runbook, "atlas") is None
            await owner.execute(
                "UPDATE document_indexes SET chunk_count = 2 WHERE document_id = $1",
                runbook,
            )
            await owner.execute(
                "UPDATE document_chunks SET ordinal = 2 WHERE id = $1", second
            )
            assert await reader.read(runbook, "atlas") is None
            await owner.execute(
                "UPDATE document_chunks SET ordinal = 1 WHERE id = $1", second
            )
            assert await reader.read(runbook, "atlas") == rows
            async with owner.transaction():
                await owner.execute(
                    "UPDATE documents SET content = $2 WHERE id = $1", runbook, "edited"
                )
            assert await reader.read(runbook, "atlas") is None

    asyncio.run(verify())


@pytest.mark.parametrize("size", [1024, 1025])
def test_indexed_runbook_sql_byte_boundary(
    postgres_dsn, connect_to_test_database, size
):
    async def verify():
        async with (
            connect_to_test_database(postgres_dsn) as owner,
            isolated_schema(owner),
        ):
            await apply_migrations(owner, MIGRATIONS_DIR)
            runbook = await indexed_document(
                owner,
                "atlas",
                PROFILE,
                [
                    (uuid4(), "é", "é" * 384, VECTOR),
                    (uuid4(), "", "x" * (size - 770), VECTOR),
                ],
            )
            fetched = []

            class RecordingConnection:
                async def fetch(self, query, *args):
                    rows = await owner.fetch(query, *args)
                    fetched.extend(rows)
                    return rows

            @asynccontextmanager
            async def connect():
                yield RecordingConnection()

            result = await RunbookReader(connect).read(runbook, "atlas")
            if size == 1024:
                assert isinstance(result, tuple) and len(result) == 2
                assert (
                    sum(
                        len((row.context_header + row.content).encode())
                        for row in result
                    )
                    == 1024
                )
            else:
                assert result == "oversized"
                (row,) = fetched
                assert row["context_header"] is None and row["content"] is None

    asyncio.run(verify())
