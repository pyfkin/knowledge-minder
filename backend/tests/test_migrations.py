import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import datetime
from pathlib import Path
from secrets import token_hex
from shutil import copyfile
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import asyncpg  # type: ignore[import-untyped]
import pytest

from app.database.migrate import MIGRATIONS_DIR, MigrationError, apply_migrations

pytestmark = pytest.mark.postgres
TEST_DATABASE = "knowledge_minder_test"


type TestConnection = Callable[[str], AbstractAsyncContextManager[asyncpg.Connection]]


@asynccontextmanager
async def isolated_schema(connection: asyncpg.Connection) -> AsyncIterator[str]:
    schema = f"km004_{uuid4().hex}"
    await connection.execute(f"CREATE SCHEMA {schema}")
    try:
        await connection.fetchval("SELECT set_config('search_path', $1, false)", schema)
        yield schema
    finally:
        await connection.execute(f"DROP SCHEMA {schema} CASCADE")


async def applied_versions(connection: asyncpg.Connection) -> list[str]:
    rows = await connection.fetch(
        "SELECT version FROM schema_migrations ORDER BY version"
    )
    return [row["version"] for row in rows]


def test_initial_migration_creates_documents_and_is_safe_to_rerun(
    postgres_dsn: str, tmp_path: Path, connect_to_test_database: TestConnection
) -> None:
    initial_migration = "0001_create_documents.sql"
    copyfile(MIGRATIONS_DIR / initial_migration, tmp_path / initial_migration)

    async def verify() -> None:
        async with (
            connect_to_test_database(postgres_dsn) as connection,
            isolated_schema(connection),
        ):
            assert await apply_migrations(connection, tmp_path) == 1
            assert await apply_migrations(connection, tmp_path) == 0
            assert await applied_versions(connection) == ["0001_create_documents"]
            assert isinstance(
                await connection.fetchval("SELECT applied_at FROM schema_migrations"),
                datetime,
            )

            columns = await connection.fetch(
                """
                SELECT column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_schema = current_schema() AND table_name = 'documents'
                """
            )
            assert {row[0]: (row[1], row[2]) for row in columns} == {
                "id": ("uuid", "NO"),
                "title": ("text", "NO"),
                "content": ("text", "NO"),
                "source_url": ("text", "YES"),
                "created_at": ("timestamp with time zone", "NO"),
                "updated_at": ("timestamp with time zone", "NO"),
            }
            document = await connection.fetchrow(
                "INSERT INTO documents (title, content) VALUES ('Title', 'Body') RETURNING *"
            )
            assert isinstance(document["id"], UUID)
            assert document["id"].version == 4
            assert document["source_url"] is None
            assert isinstance(document["created_at"], datetime)
            assert document["created_at"].utcoffset() is not None
            assert document["updated_at"] == document["created_at"]
            with pytest.raises(asyncpg.UniqueViolationError):
                await connection.execute(
                    "INSERT INTO documents (id, title, content) VALUES ($1, 'Other', 'Body')",
                    document["id"],
                )

    asyncio.run(verify())


@pytest.mark.parametrize(
    "failure_sql",
    [
        "SELECT 1 / 0;",
        "ALTER TABLE schema_migrations ADD CHECK (version <> '0002_add_second');",
    ],
    ids=["migration-sql", "version-registration"],
)
def test_order_rollback_and_retry(
    postgres_dsn: str,
    tmp_path: Path,
    failure_sql: str,
    connect_to_test_database: TestConnection,
) -> None:
    (tmp_path / "0003_add_third.sql").write_text(
        "CREATE TABLE third_step (id int);", encoding="utf-8"
    )
    second = tmp_path / "0002_add_second.sql"
    second_sql = (
        "CREATE TABLE second_step (id int PRIMARY KEY REFERENCES first_step(id));"
    )
    second.write_text(f"{second_sql}\n{failure_sql}", encoding="utf-8")
    (tmp_path / "0001_add_first.sql").write_text(
        "CREATE TABLE first_step (id int PRIMARY KEY);", encoding="utf-8"
    )

    async def verify() -> None:
        async with (
            connect_to_test_database(postgres_dsn) as connection,
            isolated_schema(connection),
        ):
            with pytest.raises(MigrationError, match="0002_add_second.sql"):
                await apply_migrations(connection, tmp_path)

            assert await applied_versions(connection) == ["0001_add_first"]
            assert (
                await connection.fetchval("SELECT to_regclass('first_step')")
                is not None
            )
            assert (
                await connection.fetchval("SELECT to_regclass('second_step')") is None
            )
            assert await connection.fetchval("SELECT to_regclass('third_step')") is None

            second.write_text(second_sql, encoding="utf-8")
            assert await apply_migrations(connection, tmp_path) == 2
            assert await applied_versions(connection) == [
                "0001_add_first",
                "0002_add_second",
                "0003_add_third",
            ]
            assert (
                await connection.fetchval("SELECT to_regclass('third_step')")
                is not None
            )
            assert await apply_migrations(connection, tmp_path) == 0

    asyncio.run(verify())


def test_migration_cli_against_disposable_postgres(
    postgres_dsn: str, connect_to_test_database: TestConnection
) -> None:
    expected_versions = sorted(path.stem for path in MIGRATIONS_DIR.glob("*.sql"))

    async def verify() -> None:
        role = f"km004_cli_{uuid4().hex}"
        password = token_hex(16)
        async with connect_to_test_database(postgres_dsn) as connection:
            await connection.execute(f"CREATE ROLE {role} LOGIN PASSWORD '{password}'")
            try:
                await connection.execute(
                    f"GRANT USAGE ON SCHEMA km_extensions TO {role}"
                )
                async with isolated_schema(connection) as schema:
                    await connection.execute(
                        f"GRANT USAGE, CREATE ON SCHEMA {schema} TO {role}"
                    )
                    await connection.execute(
                        f"ALTER ROLE {role} SET search_path TO {schema}"
                    )
                    env = {
                        key: value
                        for key, value in os.environ.items()
                        if not key.upper().startswith(
                            ("POSTGRES_", "PG", "KM_TEST_POSTGRES_")
                        )
                    }
                    env.update(
                        POSTGRES_DB=TEST_DATABASE,
                        POSTGRES_USER=role,
                        POSTGRES_PASSWORD=password,
                        POSTGRES_PORT=str(urlsplit(postgres_dsn).port),
                    )
                    for expected_count in (len(expected_versions), 0):
                        result = await asyncio.to_thread(
                            subprocess.run,
                            [sys.executable, "-m", "app.database.migrate"],
                            cwd=MIGRATIONS_DIR.parent,
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=30,
                            check=False,
                        )
                        assert result.returncode == 0, result.stderr
                        assert (
                            result.stdout == f"Applied {expected_count} migration(s).\n"
                        )
                        assert result.stderr == ""
                    assert await applied_versions(connection) == expected_versions
                    assert (
                        await connection.fetchval("SELECT to_regclass('documents')")
                        is not None
                    )
            finally:
                await connection.execute(
                    f"REVOKE USAGE ON SCHEMA km_extensions FROM {role}"
                )
                await connection.execute(f"DROP ROLE {role}")

    asyncio.run(verify())


@pytest.mark.parametrize(
    "change",
    ["ALTER EXTENSION vector SET SCHEMA public", "DROP EXTENSION vector CASCADE"],
)
def test_provisioning_failure(postgres_dsn, connect_to_test_database, change):
    async def verify():
        async with connect_to_test_database(postgres_dsn) as db, isolated_schema(db):
            transaction = db.transaction()
            await transaction.start()
            try:
                await db.execute(change)
                with pytest.raises(MigrationError, match="0002"):
                    await apply_migrations(db, MIGRATIONS_DIR)
                assert await applied_versions(db) == ["0001_create_documents"]
                assert (
                    await db.fetchval("SELECT to_regclass('document_indexes')") is None
                )
            finally:
                await transaction.rollback()

    asyncio.run(verify())


VECTOR = "[" + ",".join(["1"] + ["0"] * 1023) + "]"
PARENT = "INSERT INTO document_indexes(document_id,content_hash,index_fingerprint,profile_hash,chunk_count) VALUES($1,$2,$2,$2,1)"
CHUNK = """INSERT INTO document_chunks(document_id,ordinal,context_header,content,content_hash,embedding)
VALUES($1,$2,$3,$4,$5,$6::text::km_extensions.vector)"""
STATE = """SELECT i.chunk_count,c.content FROM document_indexes i LEFT JOIN document_chunks c USING(document_id)"""


async def publish(db, doc, body):
    await db.execute(PARENT, doc, "a" * 64)
    await db.execute(CHUNK, doc, 0, "Header", body, "b" * 64, VECTOR)


def test_populated_upgrade_and_storage(
    postgres_dsn, connect_to_test_database, tmp_path
):
    async def verify():
        async with connect_to_test_database(postgres_dsn) as db, isolated_schema(db):
            initial = "0001_create_documents.sql"
            copyfile(MIGRATIONS_DIR / initial, tmp_path / initial)
            assert await apply_migrations(db, tmp_path) == 1
            doc = await db.fetchval(
                "INSERT INTO documents(title,content) VALUES('t','c') RETURNING id"
            )
            assert await apply_migrations(db, MIGRATIONS_DIR) == 1
            assert await apply_migrations(db, MIGRATIONS_DIR) == 0
            assert await db.fetchval(
                "SELECT service_name IS NULL FROM documents WHERE id=$1", doc
            )
            for service in ("A", "a ", "a\n", "_a", "é", "a" * 65, ""):
                with pytest.raises(asyncpg.CheckViolationError):
                    await db.execute("UPDATE documents SET service_name=$1", service)
            await db.execute("UPDATE documents SET service_name=$1", "a.0_" * 16)
            await publish(db, doc, "Body")
            assert (
                await db.fetchval("SELECT search_vector::text FROM document_chunks")
                == "'body':2 'header':1"
            )
            assert await db.fetchval(
                "SELECT indexdef LIKE '% USING gin (search_vector)' FROM pg_indexes WHERE schemaname=current_schema() AND indexname='document_chunks_search_idx'"
            )
            assert (
                await db.fetchval(
                    "SELECT embedding OPERATOR(km_extensions.<=>) $1::text::km_extensions.vector FROM document_chunks",
                    VECTOR,
                )
                == 0
            )
            for sql in [
                "UPDATE document_indexes SET chunk_count=0",
                "UPDATE document_indexes SET chunk_count=4097",
                "UPDATE document_indexes SET content_hash=repeat('A',64)",
                "UPDATE document_indexes SET profile_hash=repeat('0',63)",
                "UPDATE document_indexes SET index_fingerprint=repeat('a',65)",
                "UPDATE document_chunks SET content_hash='x'",
                "UPDATE document_chunks SET ordinal=-1",
                "UPDATE document_chunks SET ordinal=4096",
                "UPDATE document_chunks SET content=''",
                "UPDATE document_chunks SET content=repeat('é',385)",
                "UPDATE document_chunks SET context_header=repeat('é',65)",
            ]:
                with pytest.raises(asyncpg.CheckViolationError):
                    await db.execute(sql)
            with pytest.raises(asyncpg.UniqueViolationError):
                await db.execute(PARENT, doc, "a" * 64)
            with pytest.raises(asyncpg.UniqueViolationError):
                await db.execute(CHUNK, doc, 0, "", "x", "a" * 64, VECTOR)
            with pytest.raises(asyncpg.ForeignKeyViolationError):
                await db.execute(PARENT, uuid4(), "a" * 64)
            with pytest.raises(asyncpg.CheckViolationError):
                await db.execute(
                    CHUNK, doc, 1, "", "x", "a" * 64, VECTOR.replace("1", "0")
                )
            with pytest.raises(asyncpg.DataError):
                await db.execute(CHUNK, doc, 1, "", "x", "a" * 64, "[1]")
            await db.execute(CHUNK, doc, 4095, "é" * 64, "é" * 384, "a" * 64, VECTOR)
            await db.execute("UPDATE document_indexes SET chunk_count=4096")
            await db.execute("DELETE FROM documents")
            assert not await db.fetch(STATE)
            assert not await db.fetch("SELECT id FROM document_chunks")

    asyncio.run(verify())


def test_restricted_publication_and_invalidation(
    postgres_dsn, connect_to_test_database
):
    async def verify():
        role = "km015_" + uuid4().hex
        async with (
            connect_to_test_database(postgres_dsn) as db,
            connect_to_test_database(postgres_dsn) as other,
            isolated_schema(db) as schema,
        ):
            await apply_migrations(db, MIGRATIONS_DIR)
            doc = await db.fetchval(
                "INSERT INTO documents(title,content) VALUES('t','c') RETURNING id"
            )
            await other.execute(f"SET search_path TO {schema}")
            await db.execute(
                "CREATE TEMP TABLE document_indexes_shadow(document_id uuid)"
            )
            await db.execute(
                "ALTER TABLE pg_temp.document_indexes_shadow RENAME TO document_indexes"
            )
            await db.execute(f"SET search_path TO {schema}, pg_temp")
            await db.execute(f"CREATE ROLE {role}")
            try:
                await db.execute(
                    f"GRANT USAGE ON SCHEMA {schema},km_extensions TO {role}"
                )
                await db.execute(
                    f"GRANT UPDATE (service_name), SELECT ON documents TO {role}"
                )
                await db.execute(
                    f"GRANT DELETE, INSERT, SELECT ON document_indexes,document_chunks TO {role}"
                )
                await db.execute(f"SET ROLE {role}")
                assert not await db.fetchval(
                    "SELECT has_database_privilege(current_database(),'CREATE') OR has_schema_privilege('km_extensions','CREATE') OR has_schema_privilege(current_schema(),'CREATE')"
                )
                assert not await db.fetchval(
                    "SELECT has_column_privilege('documents','title','UPDATE') OR has_column_privilege('documents','content','UPDATE')"
                )
                await db.execute(
                    "UPDATE documents SET service_name=$1 WHERE id=$2", "a", doc
                )
                await publish(db, doc, "old")
                assert (
                    await db.fetchval(
                        "SELECT embedding OPERATOR(km_extensions.<=>) $1::text::km_extensions.vector FROM document_chunks",
                        VECTOR,
                    )
                    == 0
                )
                await other.execute("SET lock_timeout = '250ms'")
                async with db.transaction():
                    await db.fetchrow("SELECT * FROM documents FOR UPDATE")
                    with pytest.raises(asyncpg.LockNotAvailableError):
                        await other.execute("UPDATE documents SET title='competing'")
                    await db.execute("DELETE FROM document_indexes")
                    assert tuple(await other.fetchrow(STATE)) == (1, "old")
                    await publish(db, doc, "new")
                    assert tuple(await other.fetchrow(STATE)) == (1, "old")
                assert tuple(await other.fetchrow(STATE)) == (1, "new")
                with pytest.raises(asyncpg.UniqueViolationError):
                    async with db.transaction():
                        await db.execute("DELETE FROM document_indexes")
                        await publish(db, doc, "lost")
                        await publish(db, doc, "bad")
                assert tuple(await other.fetchrow(STATE)) == (1, "new")
                # Only the source updater needs access to title and content.
                await db.execute("RESET ROLE")
                await db.execute(
                    f"GRANT UPDATE (title,content,source_url,updated_at) ON documents TO {role}"
                )
                await db.execute(f"SET ROLE {role}")
                await db.execute(
                    "UPDATE documents SET title=title,content=content,source_url='x',service_name='b',updated_at=now()"
                )
                assert tuple(await other.fetchrow(STATE)) == (1, "new")
                await db.execute(f"SET search_path TO pg_temp,{schema}")
                tx = db.transaction()
                await tx.start()
                try:
                    await db.execute("UPDATE documents SET title='changed'")
                    assert not await db.fetch("SELECT id FROM document_chunks")
                    assert tuple(await other.fetchrow(STATE)) == (1, "new")
                finally:
                    await tx.rollback()
                assert tuple(await other.fetchrow(STATE)) == (1, "new")
                await db.execute("UPDATE documents SET content='changed'")
                assert not await other.fetch(STATE)
                assert not await other.fetch("SELECT id FROM document_chunks")
            finally:
                await db.execute("RESET ROLE")
                await db.execute(f"REVOKE USAGE ON SCHEMA km_extensions FROM {role}")
                await db.execute(f"SET search_path TO {schema},pg_temp")
                await db.execute(
                    f"REVOKE UPDATE (title,content,source_url,updated_at,service_name) ON documents FROM {role}"
                )
                await db.execute(
                    f"REVOKE ALL ON ALL TABLES IN SCHEMA {schema} FROM {role}"
                )
                await db.execute(f"REVOKE USAGE ON SCHEMA {schema} FROM {role}")
                await db.execute(f"DROP ROLE {role}")

    asyncio.run(verify())


def test_provisioning_rejects_empty_acl_foreign_owner(
    postgres_dsn, connect_to_test_database
):
    sql = (
        (MIGRATIONS_DIR.parent / "provision_vector.sql")
        .read_text(encoding="utf-8")
        .strip()
    )
    assert sql.startswith("BEGIN;") and sql.endswith("COMMIT;")
    # Keep both the valid rerun and the adversarial setup in our rollback boundary.
    body = sql.removeprefix("BEGIN;").removesuffix("COMMIT;")

    async def verify():
        async with connect_to_test_database(postgres_dsn) as db:
            tx = db.transaction()
            await tx.start()
            try:
                await db.execute(body)
                role = "km015_owner_" + uuid4().hex
                await db.execute(f"CREATE ROLE {role}")
                await db.execute(f"ALTER SCHEMA km_extensions OWNER TO {role}")
                await db.execute(f"REVOKE ALL ON SCHEMA km_extensions FROM {role}")
                assert await db.fetchval(
                    "SELECT cardinality(nspacl)=0 AND nspowner<>current_user::regrole FROM pg_namespace WHERE nspname='km_extensions'"
                )
                with pytest.raises(
                    asyncpg.RaiseError, match="Unexpected extension schema privileges"
                ):
                    await db.execute(body)
            finally:
                await tx.rollback()

    asyncio.run(verify())
