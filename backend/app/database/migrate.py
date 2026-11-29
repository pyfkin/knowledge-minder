import asyncio
import sys
from pathlib import Path

import asyncpg  # type: ignore[import-untyped]
from pydantic import ValidationError

from app.core.config import DatabaseSettings

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


class MigrationError(Exception):
    """A migration error with a message safe to display in the CLI."""


async def apply_migrations(connection: asyncpg.Connection, directory: Path) -> int:
    files = sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix == ".sql"
        ),
        key=lambda path: path.name,
    )
    await connection.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version TEXT PRIMARY KEY,
            applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    versions = await connection.fetch("SELECT version FROM schema_migrations")
    applied_versions = {row["version"] for row in versions}

    applied_count = 0
    for path in files:
        version = path.stem
        if version in applied_versions:
            continue

        try:
            sql = path.read_text(encoding="utf-8")
            async with connection.transaction():
                await connection.execute(sql)
                await connection.execute(
                    "INSERT INTO schema_migrations (version) VALUES ($1)", version
                )
        except OSError, UnicodeError, asyncpg.PostgresError:
            raise MigrationError(f"Migration {path.name} failed.") from None
        applied_count += 1

    return applied_count


async def run_migrations(settings: DatabaseSettings) -> int:
    try:
        connection = await asyncpg.connect(
            host="127.0.0.1",
            port=settings.port,
            database=settings.db,
            user=settings.user,
            password=settings.password.get_secret_value(),
            timeout=10,
        )
    except (
        asyncpg.PostgresError,
        asyncpg.InterfaceError,
        OSError,
        ValueError,
        RuntimeError,
    ):
        raise MigrationError("Could not connect to PostgreSQL.") from None

    migrations_completed = False
    try:
        applied_count = await apply_migrations(connection, MIGRATIONS_DIR)
        migrations_completed = True
        return applied_count
    finally:
        try:
            await connection.close(timeout=10)
        except Exception:  # noqa: BLE001 - Preserve the primary error and redact cleanup details.
            if migrations_completed:
                raise MigrationError(
                    "Could not close the PostgreSQL connection after migrations completed."
                ) from None


def main() -> int:
    try:
        settings = DatabaseSettings()
        applied_count = asyncio.run(run_migrations(settings))
    except ValidationError as error:
        invalid_fields = {
            field
            for item in error.errors(include_input=False, include_context=False)
            for field in item["loc"]
        }
        names = ", ".join(
            f"POSTGRES_{field.upper()}"
            for field in DatabaseSettings.model_fields
            if field in invalid_fields
        )
        print(f"Invalid database configuration ({names}).", file=sys.stderr)
        return 1
    except MigrationError as error:
        print(error, file=sys.stderr)
        return 1
    except Exception:  # noqa: BLE001 - Do not expose unexpected exceptions at the CLI boundary.
        print("Migration command failed.", file=sys.stderr)
        return 1

    print(f"Applied {applied_count} migration(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
