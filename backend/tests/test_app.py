from fastapi.testclient import TestClient

from app.main import app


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
