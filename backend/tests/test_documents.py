import asyncio
import logging
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app.core.config import DatabaseSettings
from app.database import documents
from app.main import app

DOCUMENTS_URL = "/api/v1/documents"
VALID_BODY = {"title": "Title", "content": "Body"}
PRIVATE_ERROR = "postgresql://test:private-password@127.0.0.1/test"
CLEANUP_WARNING = "Could not close the document database connection."


@pytest.fixture
def connection() -> AsyncMock:
    return AsyncMock()


@pytest.fixture(autouse=True)
def connect(monkeypatch: pytest.MonkeyPatch, connection: AsyncMock) -> AsyncMock:
    mock = AsyncMock(return_value=connection)
    monkeypatch.setattr(documents.asyncpg, "connect", mock)
    monkeypatch.setenv("POSTGRES_DB", "test")
    monkeypatch.setenv("POSTGRES_PORT", "6543")
    monkeypatch.setenv("POSTGRES_USER", "test")
    monkeypatch.setenv("POSTGRES_PASSWORD", "private-password")
    return mock


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("field", ["title", "content"])
@pytest.mark.parametrize(
    "value",
    [None, 42, "", " \t\n\u2003", "text\x00"],
    ids=["null", "wrong-type", "empty", "blank", "nul-character"],
)
def test_invalid_required_field(
    client: TestClient, connect: AsyncMock, field: str, value: object
) -> None:
    response = client.post(DOCUMENTS_URL, json={**VALID_BODY, field: value})

    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"] == ["body", field]
    assert isinstance(error["type"], str)
    assert isinstance(error["msg"], str)
    assert error["input"] == value
    connect.assert_not_called()


@pytest.mark.parametrize("field", ["title", "content"])
def test_missing_required_field(
    client: TestClient, connect: AsyncMock, field: str
) -> None:
    body = VALID_BODY.copy()
    del body[field]

    response = client.post(DOCUMENTS_URL, json=body)

    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"] == ["body", field]
    assert isinstance(error["type"], str)
    assert isinstance(error["msg"], str)
    connect.assert_not_called()


@pytest.mark.parametrize("value", [42, True, [], {}, "text\x00"])
def test_invalid_source_url(
    client: TestClient, connect: AsyncMock, value: object
) -> None:
    response = client.post(DOCUMENTS_URL, json={**VALID_BODY, "source_url": value})

    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"] == ["body", "source_url"]
    assert isinstance(error["type"], str)
    assert isinstance(error["msg"], str)
    connect.assert_not_called()


@pytest.mark.parametrize(
    ("field", "raw_value"),
    [
        ("title", r'"text\u0000\ud800"'),
        ("content", "NaN"),
        ("title", r'"\ud800"'),
        ("content", r'"\udfff"'),
        ("source_url", r'"\ud800"'),
    ],
    ids=[
        "nul-and-surrogate",
        "nan",
        "title-surrogate",
        "content-surrogate",
        "source-surrogate",
    ],
)
def test_invalid_document_text_raw_json(
    connect: AsyncMock,
    field: str,
    raw_value: str,
) -> None:
    fields = {"title": '"Title"', "content": '"Body"', field: raw_value}
    body = "{" + ", ".join(f'"{name}": {value}' for name, value in fields.items()) + "}"

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            DOCUMENTS_URL, content=body, headers={"Content-Type": "application/json"}
        )

    assert response.status_code == 422
    assert response.headers["content-type"] == "application/json"
    [error] = response.json()["detail"]
    assert error["loc"] == ["body", field]
    assert isinstance(error["type"], str)
    assert isinstance(error["msg"], str)
    connect.assert_not_called()


def test_invalid_uuid(client: TestClient, connect: AsyncMock) -> None:
    response = client.get(f"{DOCUMENTS_URL}/invalid")

    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"] == ["path", "id"]
    assert isinstance(error["type"], str)
    assert isinstance(error["msg"], str)
    connect.assert_not_called()


def test_document_configuration_failure_does_not_affect_health(
    client: TestClient, connect: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POSTGRES_PORT", "0")

    assert client.get("/health").status_code == 200
    response = client.post(DOCUMENTS_URL, json=VALID_BODY)

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    connect.assert_not_awaited()


def test_connect_failure_returns_safe_500(
    client: TestClient,
    connect: AsyncMock,
    connection: AsyncMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    connect.side_effect = OSError(PRIVATE_ERROR)

    response = client.post(DOCUMENTS_URL, json=VALID_BODY)

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert "private-password" not in response.text + caplog.text
    connect.assert_awaited_once()
    connection.close.assert_not_awaited()


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_query_failure_returns_safe_500(
    client: TestClient,
    connection: AsyncMock,
    caplog: pytest.LogCaptureFixture,
    cleanup_fails: bool,
) -> None:
    connection.fetchrow.side_effect = RuntimeError(PRIVATE_ERROR)
    if cleanup_fails:
        connection.close.side_effect = OSError(PRIVATE_ERROR)

    response = client.get(f"{DOCUMENTS_URL}/{uuid4()}")

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert "private-password" not in response.text + caplog.text
    assert (CLEANUP_WARNING in caplog.messages) == cleanup_fails
    connection.close.assert_awaited_once_with(timeout=10)


def test_connection_preserves_query_error_when_cleanup_fails(
    connection: AsyncMock, caplog: pytest.LogCaptureFixture
) -> None:
    query_error = RuntimeError(PRIVATE_ERROR)
    connection.fetchrow.side_effect = query_error
    connection.close.side_effect = OSError(PRIVATE_ERROR)

    with pytest.raises(RuntimeError) as error:
        asyncio.run(documents.select_document(DatabaseSettings(), uuid4()))

    assert error.value is query_error
    assert caplog.messages == [CLEANUP_WARNING]
    assert "private-password" not in caplog.text


@pytest.mark.parametrize("expected_status", [201, 200, 404])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_cleanup_preserves_completed_operation(
    client: TestClient,
    connect: AsyncMock,
    connection: AsyncMock,
    caplog: pytest.LogCaptureFixture,
    expected_status: int,
    cleanup_fails: bool,
) -> None:
    document_id = uuid4()
    created_at = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    payload = {**VALID_BODY, "source_url": " source text "}
    record = {
        "id": document_id,
        **payload,
        "created_at": created_at,
        "updated_at": created_at + timedelta(hours=1)
        if expected_status == 200
        else created_at,
    }
    connection.fetchrow.return_value = None if expected_status == 404 else record
    if cleanup_fails:
        connection.close.side_effect = TimeoutError(PRIVATE_ERROR)

    if expected_status == 201:
        response = client.post(DOCUMENTS_URL, json=payload)
        assert connection.fetchrow.await_args.args[1:] == (
            payload["title"],
            payload["content"],
            payload["source_url"],
        )
    else:
        response = client.get(f"{DOCUMENTS_URL}/{document_id}")
        assert connection.fetchrow.await_args.args[1:] == (document_id,)

    assert response.status_code == expected_status
    if expected_status == 404:
        assert response.json() == {"detail": "Document not found"}
    else:
        body = response.json()
        assert set(body) == set(record)
        assert UUID(body["id"]) == document_id
        assert body["title"] == record["title"]
        assert body["content"] == record["content"]
        assert body["source_url"] == record["source_url"]
        for field in ("created_at", "updated_at"):
            timestamp = datetime.fromisoformat(body[field])
            assert timestamp.utcoffset() is not None
            assert timestamp == record[field]
    connect.assert_awaited_once_with(
        host="127.0.0.1",
        port=6543,
        database="test",
        user="test",
        password="private-password",
        timeout=10,
    )
    connection.fetchrow.assert_awaited_once()
    connection.close.assert_awaited_once_with(timeout=10)
    assert (CLEANUP_WARNING in caplog.messages) == cleanup_fails
    assert "private-password" not in response.text + caplog.text
    if cleanup_fails:
        assert caplog.records[-1].levelno == logging.WARNING
        assert caplog.records[-1].exc_info is None
