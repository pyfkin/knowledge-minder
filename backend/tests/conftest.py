import os
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from urllib.parse import urlsplit

import asyncpg  # type: ignore[import-untyped]
import pytest

from app.adapters.admission import ProviderSession, use_provider_session

TEST_DATABASE = "knowledge_minder_test"


@pytest.fixture
def synthetic_provider():
    """Provide explicit admission evidence only to controlled offline tests."""
    with use_provider_session(
        ProviderSession(
            input_estimate=lambda _destination, _model, _body: 128,
            cost_bound=lambda _destination, _model, _body: 0,
            local_no_billing=True,
            max_input_tokens=4096,
            rolling_input_tokens=65_536,
            rolling_output_tokens=65_536,
        )
    ):
        yield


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


@pytest.fixture
def connect_to_test_database() -> Callable[
    [str], AbstractAsyncContextManager[asyncpg.Connection]
]:
    @asynccontextmanager
    async def connect(dsn: str) -> AsyncIterator[asyncpg.Connection]:
        try:
            connection = await asyncpg.connect(dsn, timeout=10)
        except asyncpg.PostgresError, asyncpg.InterfaceError, OSError, ValueError:
            pytest.fail(
                "Could not connect to the disposable PostgreSQL instance.",
                pytrace=False,
            )
        try:
            database = await connection.fetchval("SELECT current_database()")
            assert database == TEST_DATABASE
            yield connection
        finally:
            await connection.close(timeout=10)

    return connect
