import json
from collections.abc import Awaitable, Callable
from typing import Literal
from uuid import UUID

from pydantic import ValidationError

from app.core.config import McpConfiguration
from app.database.retrieval import Candidates
from app.domain.agent import MAX_OBSERVATION_BYTES, JsonObject, ToolError, ToolResult
from app.domain.grounded_answers import GroundedAnswerError, SourceRetrievalFailed
from app.domain.retrieval import RetrievedChunk, RetrieverPort
from app.mcp_server.contracts import (
    REFINE_SEARCH,
    RUNBOOK,
    SEARCH,
    TICKET,
    IncidentInput,
    RunbookChunk,
    RunbookOutput,
    SearchInput,
    SearchMatch,
    SearchOutput,
    TicketInput,
    failure,
)
from app.services.retrieval import authorized_search_query

type ReadRunbook = Callable[
    [UUID, str], Awaitable[Candidates | Literal["oversized"] | None]
]
_INPUT_MODELS: dict[str, type[SearchInput | IncidentInput]] = {
    SEARCH: SearchInput,
    RUNBOOK: IncidentInput,
    TICKET: TicketInput,
}


def _fits(observation: JsonObject) -> bool:
    return len(observation.text.encode("utf-8")) <= MAX_OBSERVATION_BYTES


def _search_output(chunks: tuple[RetrievedChunk, ...], cap: int) -> JsonObject:
    matches = [
        SearchMatch(
            incident_id=str(chunk.document_id),
            chunk_id=str(chunk.chunk_id),
            ordinal=chunk.ordinal,
            context_header=chunk.context_header[:cap],
            excerpt=chunk.content[:cap],
            truncated=max(len(chunk.content), len(chunk.context_header)) > cap,
        )
        for chunk in chunks
    ]
    return JsonObject.from_mapping(
        SearchOutput(
            matches=matches, guidance=REFINE_SEARCH if not matches else None
        ).model_dump(mode="json", exclude_none=True)
    )


def _compact_search(chunks: tuple[RetrievedChunk, ...]) -> ToolResult:
    high = max((max(len(c.content), len(c.context_header)) for c in chunks), default=0)
    full = _search_output(chunks, high)
    if _fits(full):
        return ToolResult(full)
    best = _search_output(chunks, 0)
    if not _fits(best):
        return failure(ToolError.OBSERVATION_TOO_LARGE)
    # Once any text is trimmed, further reductions also preserve every ID and ordinal.
    low = 1
    high -= 1
    while low <= high:
        middle = (low + high) // 2
        candidate = _search_output(chunks, middle)
        if _fits(candidate):
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return ToolResult(best)


class McpTools:
    def __init__(
        self,
        config: McpConfiguration,
        retriever: RetrieverPort,
        read_runbook: ReadRunbook,
    ) -> None:
        self._config = config
        self._retriever = retriever
        self._read_runbook = read_runbook

    async def execute(self, name: str, arguments: JsonObject) -> ToolResult:
        values = json.loads(arguments.text)
        input_model = _INPUT_MODELS.get(name)
        if input_model is None:
            return failure(ToolError.INVALID_ARGUMENTS)
        try:
            inputs = input_model.model_validate(values)
        except ValidationError:
            return failure(ToolError.INVALID_ARGUMENTS)
        try:
            if isinstance(inputs, SearchInput):
                return await self._search(inputs)
            incident = UUID(inputs.incident_id)
            if isinstance(inputs, TicketInput):
                if incident not in self._config.incident_ids:
                    return failure(ToolError.UNAVAILABLE, tool=name)
                return failure(
                    ToolError.UNAVAILABLE, tool=name, reason="approval_required"
                )
            return await self._runbook(incident)
        except GroundedAnswerError:
            return failure(ToolError.UNAVAILABLE, tool=name)

    async def _search(self, inputs: SearchInput) -> ToolResult:
        ids = self._config.incident_ids
        query = authorized_search_query(
            question=inputs.query,
            service_name=self._config.service_name,
            document_ids=ids,
            allowed_document_ids=frozenset(ids),
            limit=inputs.limit,
        )
        chunks = await self._retriever.retrieve(query=query)
        if len(chunks) > query.limit or any(
            chunk.document_id not in ids for chunk in chunks
        ):
            raise SourceRetrievalFailed("invalid_incident_result")
        return _compact_search(chunks)

    async def _runbook(self, incident_id: UUID) -> ToolResult:
        runbook = self._config.incident_runbooks.get(incident_id)
        if (
            incident_id not in self._config.incident_ids
            or runbook is None
            or runbook not in self._config.runbook_ids
        ):
            return failure(ToolError.UNAVAILABLE, tool=RUNBOOK)
        chunks = await self._read_runbook(runbook, self._config.service_name)
        if chunks == "oversized":
            return failure(ToolError.OBSERVATION_TOO_LARGE)
        if not chunks or any(
            row.document_id != runbook or row.ordinal != ordinal
            for ordinal, row in enumerate(chunks)
        ):
            return failure(ToolError.UNAVAILABLE, tool=RUNBOOK)
        output = RunbookOutput(
            incident_id=str(incident_id),
            runbook_id=str(runbook),
            complete=True,
            chunks=[
                RunbookChunk(
                    chunk_id=str(row.chunk_id),
                    ordinal=row.ordinal,
                    context_header=row.context_header,
                    content=row.content,
                )
                for row in chunks
            ],
        )
        observation = JsonObject.from_mapping(output.model_dump(mode="json"))
        if not _fits(observation):
            return failure(ToolError.OBSERVATION_TOO_LARGE)
        return ToolResult(observation)
