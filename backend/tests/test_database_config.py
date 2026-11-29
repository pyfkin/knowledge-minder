from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.core.config import DatabaseSettings
from app.database import migrate

DEFAULT_ENV_FILE = DatabaseSettings.model_config["env_file"]


@pytest.fixture(autouse=True)
def isolated_database_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Path:
    for field in ("DB", "USER", "PASSWORD", "PORT"):
        monkeypatch.delenv(f"POSTGRES_{field}", raising=False)
    env_file = tmp_path / ".env"
    monkeypatch.setitem(DatabaseSettings.model_config, "env_file", env_file)
    return env_file


@pytest.mark.parametrize("field", ["DB", "USER", "PASSWORD"])
@pytest.mark.parametrize("value", [None, ""])
def test_database_settings_require_nonempty_values(
    monkeypatch: pytest.MonkeyPatch, field: str, value: str | None
) -> None:
    for name in ("DB", "USER", "PASSWORD"):
        monkeypatch.setenv(f"POSTGRES_{name}", f"test-{name.lower()}")
    if value is None:
        monkeypatch.delenv(f"POSTGRES_{field}")
    else:
        monkeypatch.setenv(f"POSTGRES_{field}", value)

    with pytest.raises(ValidationError) as caught:
        DatabaseSettings()

    assert [item["loc"] for item in caught.value.errors()] == [(field.lower(),)]


def test_env_file_is_resolved_from_repository_root() -> None:
    assert DEFAULT_ENV_FILE == Path(__file__).resolve().parents[2] / ".env"


def test_env_file_and_process_environment_precedence(
    isolated_database_environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolated_database_environment.write_text(
        "POSTGRES_DB=file_db\nPOSTGRES_USER=file_user\n"
        "POSTGRES_PASSWORD=file-secret\nPOSTGRES_PORT=5544\nUNRELATED=value\n",
        encoding="utf-8",
    )
    backend = isolated_database_environment.parent / "backend"
    backend.mkdir()
    (backend / ".env").write_text("POSTGRES_DB=wrong_db\n", encoding="utf-8")
    monkeypatch.setenv("POSTGRES_USER", "environment_user")
    monkeypatch.setenv("POSTGRES_PASSWORD", "environment-secret")

    for directory in (backend.parent, backend):
        monkeypatch.chdir(directory)
        settings = DatabaseSettings()
        assert settings.db == "file_db"
        assert settings.user == "environment_user"
        assert settings.password.get_secret_value() == "environment-secret"
        assert settings.port == 5544
        assert "environment-secret" not in repr(settings)


@pytest.fixture
def valid_database_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_DB", "test_db")
    monkeypatch.setenv("POSTGRES_USER", "test_user")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test-password-secret")


@pytest.mark.usefixtures("valid_database_environment")
def test_missing_and_empty_port_default_to_5432(
    monkeypatch: pytest.MonkeyPatch, isolated_database_environment: Path
) -> None:
    assert DatabaseSettings().port == 5432

    isolated_database_environment.write_text("POSTGRES_PORT=\n", encoding="utf-8")
    assert DatabaseSettings().port == 5432

    isolated_database_environment.write_text("POSTGRES_PORT=5544\n", encoding="utf-8")
    monkeypatch.setenv("POSTGRES_PORT", "")
    assert DatabaseSettings().port == 5432


@pytest.mark.usefixtures("valid_database_environment")
@pytest.mark.parametrize("value", ["0", "-1", "65536", "5432.0", "not-a-port-secret"])
def test_invalid_port_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("POSTGRES_PORT", value)

    with pytest.raises(ValidationError) as caught:
        DatabaseSettings()

    assert [item["loc"] for item in caught.value.errors()] == [("port",)]
    assert "input_value" not in str(caught.value)


@pytest.mark.usefixtures("valid_database_environment")
def test_cli_config_error_does_not_display_secrets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POSTGRES_PORT", "not-a-port-secret")

    assert migrate.main() == 1

    output = capsys.readouterr()
    assert output.out == ""
    assert "POSTGRES_PORT" in output.err
    assert "secret" not in output.err


@pytest.mark.usefixtures("valid_database_environment")
def test_cli_connection_error_does_not_display_secrets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fail_connection(**kwargs: object) -> NoReturn:
        raise RuntimeError(f"Connection failed with settings: {kwargs}")

    monkeypatch.setattr(migrate.asyncpg, "connect", fail_connection)

    assert migrate.main() == 1

    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == "Could not connect to PostgreSQL.\n"


@pytest.mark.usefixtures("valid_database_environment")
@pytest.mark.parametrize(
    ("migration_fails", "expected_error"),
    [
        (True, "Migration 0001_create_documents.sql failed.\n"),
        (
            False,
            "Could not close the PostgreSQL connection after migrations completed.\n",
        ),
    ],
    ids=["preserve-migration-error", "report-cleanup-error"],
)
def test_cli_handles_connection_close_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    migration_fails: bool,
    expected_error: str,
) -> None:
    close = AsyncMock()
    connection = SimpleNamespace(close=close)

    async def connect(**settings: object) -> SimpleNamespace:
        close.side_effect = RuntimeError(f"Cleanup failed with settings: {settings}")
        return connection

    failure = migrate.MigrationError("Migration 0001_create_documents.sql failed.")
    apply = AsyncMock(return_value=1, side_effect=failure if migration_fails else None)
    monkeypatch.setattr(migrate.asyncpg, "connect", connect)
    monkeypatch.setattr(migrate, "apply_migrations", apply)

    assert migrate.main() == 1

    apply.assert_awaited_once_with(connection, migrate.MIGRATIONS_DIR)
    close.assert_awaited_once_with(timeout=10)
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == expected_error
