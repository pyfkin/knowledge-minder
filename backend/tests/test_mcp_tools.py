import asyncio
import json
from types import MappingProxyType
from uuid import UUID

import pytest
from pydantic import SecretStr

from app.core.config import McpConfiguration, load_mcp_configuration
from app.database.retrieval import ChunkCandidate
from app.domain.agent import JsonObject, ToolError
from app.domain.grounded_answers import (
    AnswerConfigurationInvalid,
    SourceRetrievalFailed,
)
from app.domain.retrieval import ACTIVE_PROFILE, RetrievedChunk, SearchQuery
from app.mcp_server.contracts import RUNBOOK, SEARCH, TICKET
from app.mcp_server.tools import McpTools

INCIDENT = UUID("aaaaaaaa-0000-0000-0000-000000000001")
UNMAPPED = UUID(int=2)
RUNBOOK_ID = UUID(int=3)
OTHER = UUID(int=4)
CHUNK = UUID(int=5)


def config() -> McpConfiguration:
    return McpConfiguration(
        "atlas",
        SecretStr("offline-test-token"),
        8001,
        "http://127.0.0.1:8001",
        (INCIDENT, UNMAPPED),
        frozenset({RUNBOOK_ID}),
        MappingProxyType({INCIDENT: RUNBOOK_ID}),
    )


class Dependencies:
    def __init__(self):
        self.queries: list[SearchQuery] = []
        self.reads: list[tuple[UUID, str]] = []
        self.chunks: tuple[RetrievedChunk, ...] = ()
        self.runbook: tuple[ChunkCandidate, ...] | str | None = None

    async def retrieve(self, *, query):
        self.queries.append(query)
        return self.chunks

    async def read(self, document_id, service):
        self.reads.append((document_id, service))
        return self.runbook

    def tools(self):
        return McpTools(config(), self, self.read)


@pytest.fixture
def settings_env(monkeypatch):
    values = {
        "MCP_SERVICE_NAME": "atlas",
        "MCP_BEARER_TOKEN": "offline-test-token",
        "MCP_PORT": "8001",
        "MCP_ALLOWED_ORIGIN": "http://127.0.0.1:8001",
        "MCP_INCIDENT_DOCUMENT_IDS": json.dumps([str(INCIDENT), str(UNMAPPED)]),
        "MCP_RUNBOOK_DOCUMENT_IDS": json.dumps([str(RUNBOOK_ID)]),
        "MCP_INCIDENT_RUNBOOK_MAP": json.dumps({str(INCIDENT): str(RUNBOOK_ID)}),
        "RAG_ALLOWED_DOCUMENT_IDS": json.dumps(
            list(map(str, (INCIDENT, UNMAPPED, RUNBOOK_ID)))
        ),
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)


def test_loads_immutable_subset(settings_env):
    loaded = load_mcp_configuration()
    assert loaded == config()
    assert isinstance(loaded.incident_runbooks, MappingProxyType)


def test_upstream_rag_scope_still_normalizes_duplicates(settings_env, monkeypatch):
    monkeypatch.setenv(
        "RAG_ALLOWED_DOCUMENT_IDS",
        json.dumps(
            [str(INCIDENT), str(INCIDENT).upper(), str(UNMAPPED), str(RUNBOOK_ID)]
        ),
    )
    assert load_mcp_configuration() == config()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("RAG_ALLOWED_DOCUMENT_IDS", None),
        ("RAG_ALLOWED_DOCUMENT_IDS", "[]"),
        ("RAG_ALLOWED_DOCUMENT_IDS", json.dumps([str(INCIDENT), str(UNMAPPED)])),
        ("RAG_ALLOWED_DOCUMENT_IDS", json.dumps([str(RUNBOOK_ID)])),
        ("MCP_RUNBOOK_DOCUMENT_IDS", json.dumps([str(RUNBOOK_ID)] * 2)),
        (
            "MCP_INCIDENT_DOCUMENT_IDS",
            json.dumps([str(INCIDENT), str(INCIDENT).upper()]),
        ),
        ("MCP_INCIDENT_DOCUMENT_IDS", '["not-a-uuid"]'),
        ("MCP_INCIDENT_RUNBOOK_MAP", json.dumps({str(INCIDENT): str(OTHER)})),
        ("MCP_INCIDENT_RUNBOOK_MAP", json.dumps({str(OTHER): str(RUNBOOK_ID)})),
        (
            "MCP_INCIDENT_RUNBOOK_MAP",
            json.dumps(
                {str(INCIDENT): str(RUNBOOK_ID), str(INCIDENT).upper(): str(RUNBOOK_ID)}
            ),
        ),
        (
            "MCP_INCIDENT_RUNBOOK_MAP",
            f'{{"{INCIDENT}":"{RUNBOOK_ID}","{INCIDENT}":"{RUNBOOK_ID}"}}',
        ),
    ],
)
def test_inconsistent_scope_fails_closed(settings_env, monkeypatch, key, value):
    if value is None:
        monkeypatch.delenv(key)
    else:
        monkeypatch.setenv(key, value)
    with pytest.raises(AnswerConfigurationInvalid, match="^invalid_mcp_configuration$"):
        load_mcp_configuration()


def call(deps, name, args):
    return asyncio.run(deps.tools().execute(name, JsonObject.from_mapping(args)))


@pytest.mark.parametrize(
    ("name", "args"),
    [
        (SEARCH, {"query": "x", "limit": True}),
        (SEARCH, {"query": "x", "limit": 1.0}),
        (SEARCH, {"query": "x", "limit": "1"}),
        (SEARCH, {"query": "x", "limit": 4}),
        (SEARCH, {"query": "é" * 48 + "x"}),
        (SEARCH, {"query": " \t"}),
        (SEARCH, {"query": "synthetic@example.test"}),
        (SEARCH, {"query": "a\0"}),
        (SEARCH, {"query": "x", "service": "atlas"}),
        (RUNBOOK, {"incident_id": "../runbook"}),
        (
            TICKET,
            {"incident_id": str(INCIDENT), "update": "ok", "plan": "é" * 80 + "x"},
        ),
        ("unknown", {}),
    ],
)
def test_invalid_arguments_do_no_io(name, args):
    deps = Dependencies()
    result = call(deps, name, args)
    assert result.error is ToolError.INVALID_ARGUMENTS
    assert json.loads(result.observation.text) == {
        "error": "invalid_arguments",
        "guidance": "Check the tool input schema and correct the arguments.",
    }
    assert not deps.queries and not deps.reads


def test_search_scope_order_and_compaction():
    deps = Dependencies()
    args = {"query": "é" * 48}
    assert json.loads(call(deps, SEARCH, args).observation.text) == {
        "matches": [],
        "guidance": "Refine the query or report insufficient evidence.",
    }
    assert deps.queries == [
        SearchQuery(
            args["query"],
            "atlas",
            config().incident_ids,
            ACTIVE_PROFILE.profile_hash,
            3,
        )
    ]
    deps.chunks = (
        RetrievedChunk(CHUNK, UNMAPPED, 2, "h" * 128, 'é"\\' * 150, 0.2),
        RetrievedChunk(UUID(int=6), INCIDENT, 1, "header", "ev" * 380, 0.1),
    )
    result = call(deps, SEARCH, args)
    assert result.error is None
    assert len(result.observation.text.encode()) <= 1024
    first, second = json.loads(result.observation.text)["matches"]
    assert [first["chunk_id"], second["chunk_id"]] == [
        str(c.chunk_id) for c in deps.chunks
    ]
    for match, chunk in zip((first, second), deps.chunks, strict=True):
        assert match["incident_id"] == str(chunk.document_id)
        assert match["ordinal"] == chunk.ordinal
        assert match["truncated"] and chunk.content.startswith(match["excerpt"])
    deps.chunks = (RetrievedChunk(CHUNK, OTHER, 0, "", "private", 0.1),)
    assert call(deps, SEARCH, args).error is ToolError.UNAVAILABLE


def test_known_retrieval_error_is_safe(monkeypatch):
    deps = Dependencies()

    async def failed(*, query):
        raise SourceRetrievalFailed("PRIVATE")

    monkeypatch.setattr(deps, "retrieve", failed)
    assert json.loads(call(deps, SEARCH, {"query": "sample"}).observation.text) == {
        "error": "tool_unavailable",
        "guidance": "Report insufficient evidence if retrieval is unavailable.",
    }


def test_runbook_scope_and_ticket_refusal():
    deps = Dependencies()
    for incident in (UNMAPPED, OTHER):
        assert (
            call(deps, RUNBOOK, {"incident_id": str(incident)}).error
            is ToolError.UNAVAILABLE
        )
    assert not deps.reads
    args = {"incident_id": str(INCIDENT).upper(), "update": "é" * 80, "plan": "review"}
    first = call(deps, TICKET, args)
    assert json.loads(first.observation.text) == {
        "error": "tool_unavailable",
        "guidance": "Stop and request human approval.",
        "reason": "approval_required",
    }
    unauthorized = call(deps, TICKET, {**args, "incident_id": str(OTHER)})
    assert unauthorized.error is ToolError.UNAVAILABLE
    assert json.loads(unauthorized.observation.text) == {
        "error": "tool_unavailable",
        "guidance": "Use search_incidents to find a relevant incident, or report insufficient evidence.",
    }
    assert not deps.queries and not deps.reads
    assert (
        call(deps, RUNBOOK, {"incident_id": str(INCIDENT)}).error
        is ToolError.UNAVAILABLE
    )
    assert deps.reads == [(RUNBOOK_ID, "atlas")]


@pytest.mark.parametrize("size", [1024, 1025])
def test_complete_runbook_canonical_byte_boundary(size):
    deps = Dependencies()
    args = {"incident_id": str(INCIDENT)}
    deps.runbook = (
        ChunkCandidate(CHUNK, RUNBOOK_ID, 0, "heading", 'é"\\'),
        ChunkCandidate(UUID(int=6), RUNBOOK_ID, 1, "", "x"),
    )
    sample = call(deps, RUNBOOK, args)
    extra = size - len(sample.observation.text.encode())
    deps.runbook = (
        deps.runbook[0],
        ChunkCandidate(UUID(int=6), RUNBOOK_ID, 1, "", "x" * (extra + 1)),
    )
    result = call(deps, RUNBOOK, args)
    if size == 1024:
        payload = json.loads(result.observation.text)
        assert result.error is None and len(result.observation.text.encode()) == 1024
        assert payload["complete"] is True and payload["runbook_id"] == str(RUNBOOK_ID)
        assert [row["ordinal"] for row in payload["chunks"]] == [0, 1]
        assert payload["chunks"][0]["content"] == 'é"\\'
    else:
        assert result.observation.text == '{"error":"observation_too_large"}'
    deps.runbook = "oversized"
    assert call(deps, RUNBOOK, args).error is ToolError.OBSERVATION_TOO_LARGE
