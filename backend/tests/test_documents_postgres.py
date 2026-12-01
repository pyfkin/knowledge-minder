import asyncio
from collections.abc import Callable, Iterator
from contextlib import AbstractAsyncContextManager
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import asyncpg  # type: ignore[import-untyped]
import pytest
from fastapi.testclient import TestClient

from app.database.migrate import MIGRATIONS_DIR, apply_migrations
from app.main import app
from app.schemas.documents import DocumentResponse

pytestmark = pytest.mark.postgres


@pytest.fixture
def client(
    postgres_dsn: str,
    connect_to_test_database: Callable[
        [str], AbstractAsyncContextManager[asyncpg.Connection]
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    async def migrate() -> None:
        async with connect_to_test_database(postgres_dsn) as connection:
            await apply_migrations(connection, MIGRATIONS_DIR)

    url = urlsplit(postgres_dsn)
    assert url.port and url.username and url.password
    monkeypatch.setenv("POSTGRES_DB", url.path.removeprefix("/"))
    monkeypatch.setenv("POSTGRES_PORT", str(url.port))
    monkeypatch.setenv("POSTGRES_USER", unquote(url.username))
    monkeypatch.setenv("POSTGRES_PASSWORD", unquote(url.password))
    asyncio.run(migrate())
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize(
    "payload",
    [
        {
            "title": "  Заголовок 📝  ",
            "content": "  Строка\nCafe\u0301 🚀\t",
            "source_url": " заметка 🌍 ",
        },
        {"title": "x", "content": "y"},
        {"title": "Title", "content": "Body", "source_url": None},
        {"title": "Title", "content": "Body", "source_url": ""},
    ],
    ids=["preserved-text", "single-character", "explicit-null", "empty-source"],
)
def test_document_round_trip(
    client: TestClient, payload: dict[str, str | None]
) -> None:
    created = client.post("/api/v1/documents", json=payload)

    assert created.status_code == 201
    body = created.json()
    assert "source_url" in body
    assert isinstance(body["created_at"], str)
    assert isinstance(body["updated_at"], str)
    document = DocumentResponse.model_validate(body)
    assert document.id.version == 4
    assert document.title == payload["title"]
    assert document.content == payload["content"]
    assert document.source_url == payload.get("source_url")
    assert document.created_at.utcoffset() is not None
    assert document.updated_at.utcoffset() is not None
    assert document.created_at == document.updated_at

    retrieved = client.get(f"/api/v1/documents/{document.id}")
    assert retrieved.status_code == 200
    retrieved_body = retrieved.json()
    assert isinstance(retrieved_body["created_at"], str)
    assert isinstance(retrieved_body["updated_at"], str)
    assert retrieved_body == body


def test_missing_document(client: TestClient) -> None:
    response = client.get(f"/api/v1/documents/{uuid4()}")

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found"}
