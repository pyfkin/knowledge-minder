from datetime import UTC, datetime
from uuid import UUID

import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core import config
from app.main import app
from app.routers import documents as document_routes
from app.routers import health
from app.schemas.documents import DocumentCreate, DocumentResponse
from app.services import documents, grounded_answers


def test_health_returns_ok() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_openapi_describes_health_response() -> None:
    with TestClient(app) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    document = response.json()
    assert document["openapi"].startswith("3.")

    health = document["paths"]["/health"]["get"]
    content = health["responses"]["200"]["content"]
    assert content["application/json"]["schema"]["$ref"] == (
        "#/components/schemas/HealthResponse"
    )
    schema = document["components"]["schemas"]["HealthResponse"]
    assert schema["type"] == "object"
    assert schema["required"] == ["status"]
    assert set(schema["properties"]) == {"status"}
    assert schema["properties"]["status"]["type"] == "string"
    assert schema["properties"]["status"]["const"] == "ok"


def test_openapi_describes_both_document_body_limit_responses() -> None:
    with TestClient(app) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    content = response.json()["paths"]["/api/v1/documents"]["post"]["responses"]["413"][
        "content"
    ]
    assert set(content) == {"text/plain", "application/json"}
    assert content["text/plain"]["schema"] == {"type": "string"}
    assert content["application/json"]["schema"] == {
        "type": "object",
        "properties": {"detail": {"type": "string"}},
        "required": ["detail"],
    }


def test_swagger_ui_points_to_openapi() -> None:
    with TestClient(app) as client:
        response = client.get("/docs")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "/openapi.json" in response.text


def test_existing_api_is_independent_of_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    document = DocumentResponse(
        id=UUID(int=1),
        title="Synthetic title",
        content="Synthetic body",
        source_url=None,
        created_at=now,
        updated_at=now,
    )

    def fail(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Existing API attempted LLM configuration or provider traffic")

    async def create(payload: DocumentCreate) -> DocumentResponse:
        assert payload.title == document.title
        return document

    async def get(document_id: UUID) -> DocumentResponse:
        assert document_id == document.id
        return document

    monkeypatch.setattr(grounded_answers, "load_llm_settings", fail)
    monkeypatch.setattr(config, "LLMSettings", fail)
    monkeypatch.setattr(config, "load_llm_settings", fail)
    monkeypatch.setattr(httpx2.AsyncClient, "send", fail)
    monkeypatch.setattr(documents, "create_document", create)
    monkeypatch.setattr(documents, "get_document", get)
    with TestClient(app) as client:
        assert client.get("/docs").status_code == 200
        assert client.get("/health").status_code == 200
        assert client.get("/openapi.json").status_code == 200
        created = client.post(
            "/api/v1/documents",
            json={"title": document.title, "content": document.content},
        )
        retrieved = client.get(f"/api/v1/documents/{document.id}")
    assert created.status_code == 201
    assert retrieved.status_code == 200
    assert created.json() == retrieved.json() == document.model_dump(mode="json")


def test_only_answer_operation_added() -> None:
    baseline = FastAPI(title="Knowledge Minder")
    baseline.include_router(health.router)
    baseline.include_router(document_routes.router)
    with TestClient(app) as client:
        current = client.get("/openapi.json").json()
    v2 = current["paths"].pop("/api/v2/answers")["post"]
    assert set(v2["responses"]) == {"200", "400", "413", "422", "500"}
    assert set(v2["responses"]["200"]["content"]) == {"text/event-stream"}
    assert v2["requestBody"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/RagAnswerRequest"
    }
    v2_request = current["components"]["schemas"].pop("RagAnswerRequest")
    assert set(v2_request["required"]) == {"question", "service_name", "document_ids"}
    assert v2_request["additionalProperties"] is False
    operation = current["paths"].pop("/api/v1/answers")
    assert set(operation) == {"post"}
    post = operation["post"]
    assert (
        post["requestBody"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/AnswerRequest"
    )
    schemas = current["components"]["schemas"]
    request = schemas.pop("AnswerRequest")
    assert request["additionalProperties"] is False
    assert request["properties"]["additional_document_ids"]["maxItems"] == 5
    assert current == baseline.openapi()
    responses = post["responses"]
    assert set(responses) == {"200", "400", "413", "422", "500"}
    assert set(responses["200"]["content"]) == {"text/event-stream"}
    assert set(responses["413"]["content"]) == {"text/plain", "application/json"}
    for status, detail in [
        ("400", "Invalid request body"),
        ("422", "Invalid answer request"),
        ("500", "Internal server error"),
    ]:
        assert responses[status]["content"]["application/json"]["example"] == {
            "detail": detail
        }
