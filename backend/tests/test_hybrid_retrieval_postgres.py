import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from uuid import UUID, uuid4

import pytest
from test_migrations import isolated_schema
from test_rag_answers import CHUNK, DATA, RagConnection, RagFlow

from app.database.migrate import MIGRATIONS_DIR, apply_migrations
from app.database.retrieval import CandidateReader
from app.domain.retrieval import ACTIVE_PROFILE, SearchQuery, content_hash
from app.services import rag_answers as rag_service

pytestmark = pytest.mark.postgres
PROFILE = ACTIVE_PROFILE.profile_hash
VECTOR = (1.0,) + (0.0,) * 1023
NEAR = (0.6, 0.8) + (0.0,) * 1022
ORTHOGONAL = (0.0, 1.0) + (0.0,) * 1022


async def indexed_document(connection, service, profile, chunks, *, document_id=None):
    document_id = document_id or uuid4()
    title, content = "T", "indexed document"
    await connection.execute(
        "INSERT INTO documents(id, title, content, service_name) VALUES($1,$2,$3,$4)",
        document_id,
        title,
        content,
        service,
    )
    await publish_chunks(connection, document_id, profile, title, content, chunks)
    return document_id


async def publish_chunks(connection, document_id, profile, title, content, chunks):
    digest = content_hash(content)
    await connection.execute(
        """
        INSERT INTO document_indexes
            (document_id, content_hash, index_fingerprint, profile_hash, chunk_count)
        VALUES ($1,$2,$3,$4,$5)
        """,
        document_id,
        digest,
        ACTIVE_PROFILE.index_fingerprint(title, digest),
        profile,
        len(chunks),
    )
    await connection.executemany(
        """
        INSERT INTO document_chunks
            (id, document_id, ordinal, context_header, content, content_hash, embedding)
        VALUES ($1,$2,$3,$4,$5,$6,$7::text::km_extensions.vector)
        """,
        [
            (
                chunk_id,
                document_id,
                ordinal,
                header,
                body,
                content_hash(body),
                str(list(vector)),
            )
            for ordinal, (chunk_id, header, body, vector) in enumerate(chunks)
        ],
    )


def chunk_ids(candidates):
    return [chunk.chunk_id for chunk in candidates]


@pytest.mark.usefixtures("synthetic_provider")
def test_v2_workflow_discloses_only_scoped_indexed_chunks(
    postgres_dsn, connect_to_test_database, monkeypatch
):
    import json

    flow = RagFlow(monkeypatch)

    async def verify():
        async with (
            connect_to_test_database(postgres_dsn) as owner,
            isolated_schema(owner) as schema,
        ):
            await apply_migrations(owner, MIGRATIONS_DIR)
            eligible = await indexed_document(
                owner, "guides", PROFILE, [(CHUNK, "scope", "eligible", NEAR)]
            )
            excluded = []
            for idx, (name, profile) in enumerate(
                [
                    ("guides", PROFILE),
                    ("other", PROFILE),
                    ("guides", "0" * 64),
                    (None, PROFILE),
                ]
            ):
                excluded.append(
                    await indexed_document(
                        owner,
                        name,
                        profile,
                        [(UUID(int=idx + 100), "scope", "excluded", VECTOR)],
                    )
                )

            @asynccontextmanager
            async def connect():
                async with connect_to_test_database(postgres_dsn) as reader:
                    await reader.fetchval(
                        "SELECT set_config('search_path', $1, false)", schema
                    )
                    yield reader

            monkeypatch.setattr(
                rag_service, "CandidateReader", lambda: CandidateReader(connect)
            )
            authorized = [str(eligible), *(str(value) for value in excluded[1:])]
            monkeypatch.setenv("RAG_ALLOWED_DOCUMENT_IDS", json.dumps(authorized))
            conn = RagConnection(
                "2.4",
                json.dumps(
                    DATA | {"question": "scope", "document_ids": authorized}
                ).encode(),
            )
            await conn.run()
            assert conn.attempts[-1]["more_body"] is False
            event, data = conn.attempts[-1]["body"].splitlines()[:2]
            assert event == b"event: final"
            assert json.loads(data.removeprefix(b"data: "))["citations"] == [
                {"chunk_id": str(CHUNK), "document_id": str(eligible)}
            ]
            (body,) = flow.payloads()
            assert json.loads(body["messages"][1]["content"])["chunks"] == [
                {
                    "chunk_id": str(CHUNK),
                    "context_header": "scope",
                    "content": "eligible",
                }
            ]
            assert all(client.is_closed for client in flow.clients)

    asyncio.run(verify())


def test_channel_order_predicates_caps_and_lexemes(
    postgres_dsn, connect_to_test_database
):
    async def verify():
        async with (
            connect_to_test_database(postgres_dsn) as owner,
            isolated_schema(owner) as schema,
        ):
            await apply_migrations(owner, MIGRATIONS_DIR)
            ids = [UUID(int=1000 + i) for i in range(23)]
            eligible = await indexed_document(
                owner,
                "guides",
                PROFILE,
                [
                    (
                        chunk_id,
                        "headerword",
                        "bodyword common",
                        NEAR if i == 22 else ORTHOGONAL,
                    )
                    for i, chunk_id in reversed(list(enumerate(ids)))
                ],
            )
            excluded = []
            for group, (service, profile) in enumerate(
                [
                    ("guides", PROFILE),
                    ("other", PROFILE),
                    ("guides", "0" * 64),
                    (None, PROFILE),
                ]
            ):
                excluded.append(
                    await indexed_document(
                        owner,
                        service,
                        profile,
                        [
                            (UUID(int=1 + 20 * group + i), "", "common common", VECTOR)
                            for i in range(20)
                        ],
                    )
                )

            @asynccontextmanager
            async def connect():
                async with connect_to_test_database(postgres_dsn) as reader:
                    await reader.fetchval(
                        "SELECT set_config('search_path', $1, false)", schema
                    )
                    yield reader

            reader = CandidateReader(connect)
            query = SearchQuery(
                "common", "guides", (eligible, *excluded[1:]), PROFILE, 1
            )
            semantic, lexical = await reader.read(query, VECTOR)
            assert chunk_ids(semantic) == [ids[-1], *ids[:19]]
            assert chunk_ids(lexical) == ids[:20]
            assert all(chunk.document_id == eligible for chunk in (*semantic, *lexical))
            for text in ("headerword", "bodyword", "headerword bodyword"):
                _, lexical = await reader.read(replace(query, text=text), VECTOR)
                assert chunk_ids(lexical) == ids[:20]
            semantic, lexical = await reader.read(replace(query, text="?!"), VECTOR)
            assert chunk_ids(semantic) == [ids[-1], *ids[:19]]
            assert lexical == ()

    asyncio.run(verify())


def test_restricted_reader_snapshot_replacement_and_invalidation(
    postgres_dsn, connect_to_test_database
):
    async def verify():
        connect = connect_to_test_database
        role = f"km017_{uuid4().hex}"
        old_id, new_id = uuid4(), uuid4()
        async with (
            connect(postgres_dsn) as owner,
            connect(postgres_dsn) as reader,
            isolated_schema(owner) as schema,
        ):
            await apply_migrations(owner, MIGRATIONS_DIR)
            await reader.fetchval("SELECT set_config('search_path', $1, false)", schema)
            document = await indexed_document(
                owner, "guides", PROFILE, [(old_id, "", "common old", VECTOR)]
            )
            await owner.execute(f"CREATE ROLE {role}")
            try:
                await owner.execute(
                    f"GRANT USAGE ON SCHEMA {schema},km_extensions TO {role}"
                )
                await owner.execute(
                    f"GRANT SELECT ON documents,document_indexes,document_chunks TO {role}"
                )
                await reader.execute(f"SET ROLE {role}")
                assert not await reader.fetchval(
                    "SELECT has_table_privilege('document_chunks', 'INSERT')"
                )
                first_read = asyncio.Event()
                resume = asyncio.Event()

                class ObservedConnection:
                    transaction = reader.transaction

                    async def fetch(self, statement, *args):
                        rows = await reader.fetch(statement, *args)
                        if not first_read.is_set():
                            assert (
                                await reader.fetchval("SHOW transaction_isolation")
                                == "repeatable read"
                            )
                            assert (
                                await reader.fetchval("SHOW transaction_read_only")
                                == "on"
                            )
                            first_read.set()
                            await resume.wait()
                        return rows

                    def terminate(self):
                        reader.terminate()

                @asynccontextmanager
                async def observed_connection():
                    yield ObservedConnection()

                candidate_reader = CandidateReader(observed_connection)
                query = SearchQuery("common", "guides", (document,), PROFILE)
                async with asyncio.timeout(10):
                    async with asyncio.TaskGroup() as group:
                        in_flight = group.create_task(
                            candidate_reader.read(query, VECTOR)
                        )
                        await first_read.wait()
                        try:
                            async with owner.transaction():
                                await owner.execute(
                                    "DELETE FROM document_indexes WHERE document_id=$1",
                                    document,
                                )
                                await publish_chunks(
                                    owner,
                                    document,
                                    PROFILE,
                                    "T",
                                    "indexed document",
                                    [(new_id, "", "common new", VECTOR)],
                                )
                        finally:
                            resume.set()
                assert [chunk_ids(channel) for channel in in_flight.result()] == [
                    [old_id]
                ] * 2
                assert [
                    chunk_ids(channel)
                    for channel in await candidate_reader.read(query, VECTOR)
                ] == [[new_id]] * 2
                await owner.execute(
                    "UPDATE documents SET title='Edited' WHERE id=$1", document
                )
                assert await candidate_reader.read(query, VECTOR) == ((), ())
            finally:
                await reader.execute("RESET ROLE")
                await owner.execute(
                    f"REVOKE USAGE ON SCHEMA {schema},km_extensions FROM {role}"
                )
                await owner.execute(
                    f"REVOKE ALL ON ALL TABLES IN SCHEMA {schema} FROM {role}"
                )
                await owner.execute(f"DROP ROLE {role}")

    asyncio.run(verify())
