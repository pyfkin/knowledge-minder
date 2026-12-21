import json
from typing import Annotated, Literal

from mcp import types
from pydantic import AfterValidator, BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema

from app.domain.agent import JsonObject, JsonValue, ToolError, ToolResult
from app.domain.documents import require_nonblank, require_valid_text
from app.domain.grounded_answers import UUID_PATTERN


def _validate_text(value: str, limit: int) -> str:
    require_nonblank(value)
    require_valid_text(value)
    if len(value.encode("utf-8")) > limit:
        raise ValueError("text exceeds UTF-8 byte limit")
    return value


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class SearchInput(StrictModel):
    query: Annotated[
        str,
        Field(min_length=1, max_length=96),
        AfterValidator(lambda value: _validate_text(value, 96)),
    ]
    limit: int = Field(default=3, ge=1, le=3)


class IncidentInput(StrictModel):
    incident_id: str = Field(pattern=UUID_PATTERN)


DraftText = Annotated[
    str,
    Field(min_length=1, max_length=160),
    AfterValidator(lambda value: _validate_text(value, 160)),
]


class TicketInput(IncidentInput):
    update: DraftText
    plan: DraftText


class SearchMatch(StrictModel):
    incident_id: str = Field(pattern=UUID_PATTERN)
    chunk_id: str = Field(pattern=UUID_PATTERN)
    ordinal: int = Field(ge=0)
    context_header: str
    excerpt: str
    truncated: bool


type EmptySearchGuidance = Literal["Refine the query or report insufficient evidence."]
REFINE_SEARCH: EmptySearchGuidance = "Refine the query or report insufficient evidence."


class SearchOutput(StrictModel):
    model_config = ConfigDict(
        json_schema_extra={
            "if": {"properties": {"matches": {"maxItems": 0}}},
            "then": {"required": ["guidance"]},
            "else": {"not": {"required": ["guidance"]}},
        }
    )

    matches: list[SearchMatch] = Field(max_length=3)
    guidance: EmptySearchGuidance | SkipJsonSchema[None] = None


class RunbookChunk(StrictModel):
    chunk_id: str = Field(pattern=UUID_PATTERN)
    ordinal: int = Field(ge=0)
    context_header: str
    content: str


class RunbookOutput(StrictModel):
    incident_id: str = Field(pattern=UUID_PATTERN)
    runbook_id: str = Field(pattern=UUID_PATTERN)
    complete: Literal[True]
    chunks: list[RunbookChunk] = Field(min_length=1)


SEARCH = "search_incidents"
RUNBOOK = "get_runbook_steps"
TICKET = "propose_ticket_update"
INPUT_MODELS: dict[str, type[SearchInput | IncidentInput]] = {
    SEARCH: SearchInput,
    RUNBOOK: IncidentInput,
    TICKET: TicketInput,
}


def catalog() -> list[types.Tool]:
    return [
        types.Tool(
            name=name,
            description=description,
            input_schema=inputs.model_json_schema(),
            output_schema=output.model_json_schema() if output is not None else None,
            annotations=types.ToolAnnotations(
                read_only_hint=name != TICKET,
                destructive_hint=name == TICKET,
                idempotent_hint=name != TICKET,
                open_world_hint=False,
            ),
        )
        for name, description, inputs, output in (
            (
                SEARCH,
                "Find incident evidence using query (1–96 UTF-8 bytes) and optional limit (1–3).",
                SearchInput,
                SearchOutput,
            ),
            (
                RUNBOOK,
                "Read the complete mapped runbook using an incident_id from search results.",
                IncidentInput,
                RunbookOutput,
            ),
            (
                TICKET,
                "Propose for human review using incident_id, update and plan (1–160 UTF-8 bytes each for update and plan). Direct execution is refused.",
                TicketInput,
                None,
            ),
        )
    ]


def failure(
    error: ToolError, *, tool: str | None = None, reason: str | None = None
) -> ToolResult:
    payload: dict[str, JsonValue] = {"error": error.value}
    if reason is not None:
        payload["reason"] = reason
    if error is ToolError.INVALID_ARGUMENTS:
        payload["guidance"] = "Check the tool input schema and correct the arguments."
    elif error is ToolError.UNAVAILABLE:
        if reason == "approval_required":
            payload["guidance"] = "Stop and request human approval."
        elif tool in (RUNBOOK, TICKET):
            payload["guidance"] = (
                "Use search_incidents to find a relevant incident, or report insufficient evidence."
            )
        else:
            payload["guidance"] = (
                "Report insufficient evidence if retrieval is unavailable."
            )
    return ToolResult(JsonObject.from_mapping(payload), error)


def wire_result(result: ToolResult) -> types.CallToolResult:
    return types.CallToolResult(
        content=[],
        structured_content=json.loads(result.observation.text),
        is_error=result.error is not None,
    )
