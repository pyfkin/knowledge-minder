import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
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


@pytest.fixture
def postgres_dsn() -> str:
    dsn = os.environ.get("KM_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("Set KM_TEST_POSTGRES_DSN for the disposable PostgreSQL instance.")

    try:
        url = urlsplit(dsn)
        if (
            url.scheme == "postgresql"
            and url.hostname == "127.0.0.1"
            and url.port
            and url.username
            and url.password
            and url.path == f"/{TEST_DATABASE}"
            and not url.query
            and not url.fragment
        ):
            return dsn
    except ValueError:
        pass
    pytest.fail(
        "Expected a complete loopback DSN for knowledge_minder_test.", pytrace=False
    )


@asynccontextmanager
async def connect_to_test_database(dsn: str) -> AsyncIterator[asyncpg.Connection]:
    try:
        connection = await asyncpg.connect(dsn, timeout=10)
    except asyncpg.PostgresError, asyncpg.InterfaceError, OSError, ValueError:
        pytest.fail(
            "Could not connect to the disposable PostgreSQL instance.", pytrace=False
        )
    try:
        database = await connection.fetchval("SELECT current_database()")
        assert database == TEST_DATABASE
        yield connection
    finally:
        await connection.close(timeout=10)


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
    postgres_dsn: str, tmp_path: Path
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
    postgres_dsn: str, tmp_path: Path, failure_sql: str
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


def test_migration_cli_against_disposable_postgres(postgres_dsn: str) -> None:
    expected_versions = sorted(path.stem for path in MIGRATIONS_DIR.glob("*.sql"))

    async def verify() -> None:
        role = f"km004_cli_{uuid4().hex}"
        password = token_hex(16)
        async with connect_to_test_database(postgres_dsn) as connection:
            await connection.execute(f"CREATE ROLE {role} LOGIN PASSWORD '{password}'")
            try:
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
                await connection.execute(f"DROP ROLE {role}")

    asyncio.run(verify())
