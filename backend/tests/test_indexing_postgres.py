import asyncio
from contextlib import asynccontextmanager
from unittest.mock import Mock
from uuid import uuid4

import pytest
from test_migrations import isolated_schema

from app.database.indexes import IndexingError, IndexRepository
from app.database.migrate import MIGRATIONS_DIR, apply_migrations
from app.domain.grounded_answers import ProviderRequestFailed
from app.services.indexing import index_document

pytestmark = pytest.mark.postgres
VECTOR = (1.0,) + (0.0,) * 1023
STATE = """
SELECT i.indexed_at, c.id, c.ordinal, c.content
FROM document_indexes AS i
JOIN document_chunks AS c USING (document_id)
ORDER BY c.ordinal
"""


async def embed(*, texts, purpose):
    assert purpose == "document"
    return (VECTOR,) * len(texts)


def test_index_publication_visibility_and_rollback(
    postgres_dsn, connect_to_test_database
):
    async def verify():
        connect = connect_to_test_database
        role = "km016_" + uuid4().hex
        async with (
            connect(postgres_dsn) as owner,
            connect(postgres_dsn) as writer,
            isolated_schema(owner) as schema,
        ):
            await apply_migrations(owner, MIGRATIONS_DIR)
            await writer.fetchval("SELECT set_config('search_path', $1, false)", schema)
            doc = await owner.fetchval(
                "INSERT INTO documents(title,content) VALUES($1,$2) RETURNING id",
                "T",
                "# A\n# B\n# C\n# D\n# E",
            )
            await owner.execute(f"CREATE ROLE {role}")
            try:
                await owner.execute(
                    f"GRANT USAGE ON SCHEMA {schema},km_extensions TO {role}"
                )
                await owner.execute(
                    f"GRANT SELECT, UPDATE(service_name) ON documents TO {role}"
                )
                await owner.execute(
                    f"GRANT SELECT, INSERT, DELETE ON document_indexes,document_chunks TO {role}"
                )
                await writer.execute(f"SET ROLE {role}")
                assert not await writer.fetchval(
                    "SELECT has_column_privilege('documents','content','UPDATE')"
                )
                children_written = asyncio.Event()
                finish = asyncio.Event()

                class ObservedWriter:
                    def __getattr__(self, attr):
                        return getattr(writer, attr)

                    async def executemany(self, query, values):
                        await writer.executemany(query, values)
                        children_written.set()
                        await finish.wait()

                @asynccontextmanager
                async def writer_connection():
                    yield ObservedWriter()

                repo = IndexRepository(writer_connection)
                finish.set()
                assert await index_document(doc, repo, Mock(embed=embed)) == "indexed"
                old = await owner.fetch(STATE)
                assert len(old) == 5
                assert await index_document(doc, repo, Mock()) == "skipped"
                assert await owner.fetch(STATE) == old

                # Identity mismatch forces replacement while a prior index is visible.
                await owner.execute(
                    "UPDATE document_indexes SET profile_hash = repeat('0',64)"
                )
                calls = 0

                async def fail_second_batch(*, texts, purpose):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise ProviderRequestFailed("test")
                    return await embed(texts=texts, purpose=purpose)

                with pytest.raises(ProviderRequestFailed):
                    await index_document(doc, repo, Mock(embed=fail_second_batch))
                assert calls == 2
                assert await owner.fetch(STATE) == old

                children_written.clear()
                finish.clear()
                async with asyncio.timeout(10):
                    task = asyncio.create_task(
                        index_document(doc, repo, Mock(embed=embed))
                    )
                    try:
                        await children_written.wait()
                        assert await owner.fetch(STATE) == old
                    finally:
                        finish.set()
                        assert await task == "indexed"
                new = await owner.fetch(STATE)
                assert len(new) == 5 and new != old

                # An incomplete index with the correct fingerprint must rebuild.
                await owner.execute("DELETE FROM document_chunks WHERE ordinal = 2")
                incomplete = await owner.fetch(STATE)
                await owner.execute(
                    "ALTER TABLE document_chunks ADD CONSTRAINT test_reject_chunk "
                    "CHECK (ordinal < 2) NOT VALID"
                )
                with pytest.raises(IndexingError, match="publication_failed"):
                    await index_document(doc, repo, Mock(embed=embed))
                assert await owner.fetch(STATE) == incomplete
                await owner.execute(
                    "ALTER TABLE document_chunks DROP CONSTRAINT test_reject_chunk"
                )
                assert await index_document(doc, repo, Mock(embed=embed)) == "indexed"
                assert len(await owner.fetch(STATE)) == 5
                await owner.execute(
                    "UPDATE documents SET content='edited after publication'"
                )
                assert not await owner.fetch(STATE)
            finally:
                await writer.execute("RESET ROLE")
                await owner.execute(
                    f"REVOKE USAGE ON SCHEMA {schema},km_extensions FROM {role}"
                )
                await owner.execute(
                    f"REVOKE ALL ON ALL TABLES IN SCHEMA {schema} FROM {role}"
                )
                await owner.execute(f"DROP ROLE {role}")

    asyncio.run(verify())


@pytest.mark.parametrize(
    "change", ["title", "content", "delete", "metadata", "equivalent"]
)
def test_source_and_index_revalidation(change, postgres_dsn, connect_to_test_database):
    async def verify():
        connect = connect_to_test_database
        async with connect(postgres_dsn) as owner, isolated_schema(owner) as schema:
            await apply_migrations(owner, MIGRATIONS_DIR)
            doc = await owner.fetchval(
                "INSERT INTO documents(title,content) VALUES('T','body') RETURNING id"
            )

            @asynccontextmanager
            async def isolated_connection():
                async with connect(postgres_dsn) as connection:
                    await connection.fetchval(
                        "SELECT set_config('search_path', $1, false)", schema
                    )
                    yield connection

            repo = IndexRepository(isolated_connection)
            started = asyncio.Event()
            release = asyncio.Event()

            async def delayed_embed(*, texts, purpose):
                started.set()
                await release.wait()
                return await embed(texts=texts, purpose=purpose)

            async with asyncio.timeout(10):
                task = asyncio.create_task(
                    index_document(doc, repo, Mock(embed=delayed_embed))
                )
                try:
                    await started.wait()
                    if change == "equivalent":
                        assert (
                            await index_document(doc, repo, Mock(embed=embed))
                            == "indexed"
                        )
                    else:
                        updates = {
                            "title": "UPDATE documents SET title='edited' WHERE id=$1",
                            "content": "UPDATE documents SET content='edited' WHERE id=$1",
                            "delete": "DELETE FROM documents WHERE id=$1",
                            "metadata": "UPDATE documents SET service_name='updated' WHERE id=$1",
                        }
                        await owner.execute(updates[change], doc)
                    before_release = await owner.fetch(STATE)
                finally:
                    release.set()
                if change in ("title", "content", "delete"):
                    reason = (
                        "document_missing" if change == "delete" else "document_changed"
                    )
                    with pytest.raises(IndexingError, match=reason):
                        await task
                    assert not await owner.fetch(STATE)
                elif change == "equivalent":
                    assert await task == "skipped"
                    assert await owner.fetch(STATE) == before_release
                else:
                    assert await task == "indexed"
                    assert len(await owner.fetch(STATE)) == 1

    asyncio.run(verify())
