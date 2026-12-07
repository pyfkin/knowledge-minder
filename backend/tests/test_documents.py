import asyncio
import json
import logging
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch
from uuid import UUID, uuid4

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from starlette.types import Scope

from app.core.config import DatabaseSettings
from app.database import documents
from app.main import app
from app.services import documents as document_service

DOCUMENTS_URL = "/api/v1/documents"
VALID_BODY = {"title": "Title", "content": "Body"}
CLEANUP_WARNING = "Could not close the document database connection."
BODY_LIMIT = 1_048_576
SYNTHETIC_INPUT_MARKER = "synthetic-document-input"


@pytest.fixture
def synthetic_credential() -> str:
    return uuid4().hex


@pytest.fixture
def private_error(synthetic_credential: str) -> str:
    return f"postgresql://test:{synthetic_credential}@127.0.0.1/test"


@pytest.fixture
def connection() -> AsyncMock:
    return AsyncMock()


@pytest.fixture(autouse=True)
def connect(
    monkeypatch: pytest.MonkeyPatch, connection: AsyncMock, synthetic_credential: str
) -> AsyncMock:
    mock = AsyncMock(return_value=connection)
    monkeypatch.setattr(documents.asyncpg, "connect", mock)
    monkeypatch.setenv("POSTGRES_DB", "test")
    monkeypatch.setenv("POSTGRES_PORT", "6543")
    monkeypatch.setenv("POSTGRES_USER", "test")
    monkeypatch.setenv("POSTGRES_PASSWORD", synthetic_credential)
    return mock


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def multilingual_document(size: int) -> tuple[bytes, str]:
    content = f"{SYNTHETIC_INPUT_MARKER} Ж界🙂 "
    prefix = b'{"title":"Title","content":"'
    suffix = b'"}'
    remaining = size - len(prefix) - len(suffix) - len(content.encode("utf-8"))
    characters, padding = divmod(remaining, len("界".encode()))
    content += "界" * characters + " " * padding
    body = prefix + content.encode("utf-8") + suffix
    assert len(body) == size
    return body, content


@pytest.mark.parametrize(
    ("content_length", "expected_reads", "media_type", "response_body"),
    [
        (b"1048577", 0, b"text/plain; charset=utf-8", b"Content Too Large"),
        (None, 2, b"application/json", b'{"detail":"Content Too Large"}'),
        (b"12", 2, b"application/json", b'{"detail":"Content Too Large"}'),
        (b"invalid", 2, b"application/json", b'{"detail":"Content Too Large"}'),
    ],
    ids=["declared-oversize", "missing-length", "understated-length", "invalid-length"],
)
def test_oversized_document_rejected_before_parsing(
    connect: AsyncMock,
    connection: AsyncMock,
    caplog: pytest.LogCaptureFixture,
    content_length: bytes | None,
    expected_reads: int,
    media_type: bytes,
    response_body: bytes,
) -> None:
    body, content = multilingual_document(BODY_LIMIT + 1)
    assert len(body.decode("utf-8")) < BODY_LIMIT
    assert json.loads(body)["content"] == content

    headers = [(b"content-type", b"application/json")]
    if content_length is not None:
        headers.append((b"content-length", content_length))
    scope: Scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": DOCUMENTS_URL,
        "query_string": b"",
        "headers": headers,
    }
    # The third event is legal trailing JSON whitespace and must remain unread.
    receive = AsyncMock(
        side_effect=[{"type": "http.request", "body": body, "more_body": False}]
        if expected_reads == 0
        else [
            {"type": "http.request", "body": body[:BODY_LIMIT], "more_body": True},
            {"type": "http.request", "body": body[BODY_LIMIT:], "more_body": True},
            {"type": "http.request", "body": b" ", "more_body": False},
        ]
    )
    send = AsyncMock()
    with (
        patch.object(Request, "json", autospec=True, side_effect=Request.json) as parse,
        patch.object(
            document_service, "create_document", new_callable=AsyncMock
        ) as create,
        caplog.at_level(logging.DEBUG),
    ):
        asyncio.run(app(scope, receive, send))

    parse.assert_not_called()
    create.assert_not_called()
    connect.assert_not_called()
    connection.fetchrow.assert_not_called()
    assert receive.await_count == expected_reads
    start, body_event = (call.args[0] for call in send.await_args_list)
    assert start["type"] == "http.response.start"
    assert start["status"] == 413
    assert dict(start["headers"])[b"content-type"] == media_type
    assert body_event["type"] == "http.response.body"
    assert body_event["body"] == response_body
    assert SYNTHETIC_INPUT_MARKER.encode() not in body_event["body"]
    assert SYNTHETIC_INPUT_MARKER not in caplog.text


@pytest.mark.parametrize("size", [BODY_LIMIT - 1, BODY_LIMIT], ids=["below", "exact"])
def test_document_body_limit_preserves_accepted_unicode(
    client: TestClient, connect: AsyncMock, connection: AsyncMock, size: int
) -> None:
    body, content = multilingual_document(size)
    now = datetime.now(UTC)
    connection.fetchrow.return_value = {
        "id": uuid4(),
        "title": "Title",
        "content": content,
        "source_url": None,
        "created_at": now,
        "updated_at": now,
    }

    response = client.post(
        DOCUMENTS_URL, content=body, headers={"content-type": "application/json"}
    )

    assert response.status_code == 201
    assert response.json()["content"] == content
    connect.assert_awaited_once()
    connection.fetchrow.assert_awaited_once()
    assert connection.fetchrow.await_args.args[1:] == ("Title", content, None)
    connection.close.assert_awaited_once_with(timeout=10)


def test_malformed_json_within_body_limit(
    client: TestClient, connect: AsyncMock, connection: AsyncMock
) -> None:
    response = client.post(
        DOCUMENTS_URL, content=b'{"', headers={"content-type": "application/json"}
    )

    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["type"] == "json_invalid"
    connect.assert_not_called()
    connection.fetchrow.assert_not_called()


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
    private_error: str,
    synthetic_credential: str,
) -> None:
    connect.side_effect = OSError(private_error)

    response = client.post(DOCUMENTS_URL, json=VALID_BODY)

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert synthetic_credential not in response.text + caplog.text
    connect.assert_awaited_once()
    connection.close.assert_not_awaited()


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_query_failure_returns_safe_500(
    client: TestClient,
    connection: AsyncMock,
    caplog: pytest.LogCaptureFixture,
    private_error: str,
    synthetic_credential: str,
    cleanup_fails: bool,
) -> None:
    connection.fetchrow.side_effect = RuntimeError(private_error)
    if cleanup_fails:
        connection.close.side_effect = OSError(private_error)

    response = client.get(f"{DOCUMENTS_URL}/{uuid4()}")

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert synthetic_credential not in response.text + caplog.text
    assert (CLEANUP_WARNING in caplog.messages) == cleanup_fails
    connection.close.assert_awaited_once_with(timeout=10)


def test_connection_preserves_query_error_when_cleanup_fails(
    connection: AsyncMock,
    caplog: pytest.LogCaptureFixture,
    private_error: str,
    synthetic_credential: str,
) -> None:
    query_error = RuntimeError(private_error)
    connection.fetchrow.side_effect = query_error
    connection.close.side_effect = OSError(private_error)

    with pytest.raises(RuntimeError) as error:
        asyncio.run(documents.select_document(DatabaseSettings(), uuid4()))

    assert error.value is query_error
    assert caplog.messages == [CLEANUP_WARNING]
    assert synthetic_credential not in caplog.text


@pytest.mark.parametrize("expected_status", [201, 200, 404])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_cleanup_preserves_completed_operation(
    client: TestClient,
    connect: AsyncMock,
    connection: AsyncMock,
    caplog: pytest.LogCaptureFixture,
    private_error: str,
    synthetic_credential: str,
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
        connection.close.side_effect = TimeoutError(private_error)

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
        password=synthetic_credential,
        timeout=10,
    )
    connection.fetchrow.assert_awaited_once()
    connection.close.assert_awaited_once_with(timeout=10)
    assert (CLEANUP_WARNING in caplog.messages) == cleanup_fails
    assert synthetic_credential not in response.text + caplog.text
    if cleanup_fails:
        assert caplog.records[-1].levelno == logging.WARNING
        assert caplog.records[-1].exc_info is None
