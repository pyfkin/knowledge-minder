import asyncio
import json
from collections.abc import Callable, Iterator
from contextlib import AbstractAsyncContextManager
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import asyncpg  # type: ignore[import-untyped]
import httpx2
import pytest
from fastapi.testclient import TestClient

from app.adapters.ollama import make_llm_http_client
from app.core.config import DatabaseSettings, LLMSettings
from app.database.documents import select_document_excerpt, select_source_offers
from app.database.migrate import MIGRATIONS_DIR, apply_migrations
from app.domain.grounded_answers import DocumentExcerpt, SourceOffer
from app.main import app
from app.schemas.documents import DocumentResponse
from app.services import grounded_answers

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
    monkeypatch.setattr(
        DatabaseSettings,
        "model_config",
        {**DatabaseSettings.model_config, "env_file": None},
    )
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


@pytest.mark.parametrize("disappears", [False, True])
@pytest.mark.usefixtures("synthetic_provider")
def test_source_projections_and_answer(
    client: TestClient,
    postgres_dsn: str,
    connect_to_test_database: Callable[
        [str], AbstractAsyncContextManager[asyncpg.Connection]
    ],
    monkeypatch: pytest.MonkeyPatch,
    disappears: bool,
) -> None:
    primary, extra, other, missing = (uuid4() for _ in range(4))
    title = "表" * 2048
    text = "🌍" * 8192
    cited = primary if disappears else extra
    requests: list[dict] = []

    async def provider(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        requests.append(body)
        data = json.loads(body["messages"][1]["content"])
        assert data["excerpts"] == [{"document_id": str(primary), "text": "Overview"}]
        if len(requests) == 1:
            assert data["offers"] == [{"document_id": str(extra), "title": title[:42]}]
            if disappears:
                async with connect_to_test_database(postgres_dsn) as connection:
                    await connection.execute(
                        "DELETE FROM documents WHERE id = $1", extra
                    )
            message = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "read",
                        "function": {
                            "name": "get_source_excerpt",
                            "arguments": json.dumps({"document_id": str(extra)}),
                        },
                    }
                ],
            }
            finish = "tool_calls"
        else:
            tool = body["messages"][-1]
            assert tool["tool_call_id"] == "read"
            expected = (
                {"error": "source_unavailable"}
                if disappears
                else {"document_id": str(extra), "text": text[:128]}
            )
            assert json.loads(tool["content"]) == expected
            message = {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "status": "answered",
                        "text": "Available.",
                        "reasoning": "Shown by the excerpt.",
                        "missing_information": [],
                        "cited_document_ids": [str(cited)],
                    }
                ),
            }
            finish = "stop"
        return httpx2.Response(
            200, json={"choices": [{"message": message, "finish_reason": finish}]}
        )

    monkeypatch.setattr(
        grounded_answers, "load_llm_settings", lambda: LLMSettings.model_construct()
    )
    monkeypatch.setattr(
        grounded_answers,
        "make_llm_http_client",
        lambda settings: make_llm_http_client(
            settings, transport=httpx2.MockTransport(provider)
        ),
    )

    async def exercise() -> None:
        async with connect_to_test_database(postgres_dsn) as connection:
            await connection.executemany(
                "INSERT INTO documents (id, title, content) VALUES ($1, $2, $3)",
                [
                    (primary, "Summary", "Overview"),
                    (extra, title, text),
                    (other, "Other", "Private"),
                ],
            )
        assert await select_document_excerpt(missing, 1024) is None
        for limit in (512, 1024):
            assert await select_document_excerpt(extra, limit) == DocumentExcerpt(
                extra, text[:limit]
            )
        assert await select_source_offers((other, missing, extra)) == (
            SourceOffer(other, "Other"),
            SourceOffer(extra, title[:128]),
        )
        answer = await grounded_answers.answer_question(
            question="What is available?",
            primary_document_id=primary,
            additional_document_ids=(missing, extra),
        )
        assert answer.cited_document_ids == (cited,)
        assert len(requests) == 2

    asyncio.run(exercise())
