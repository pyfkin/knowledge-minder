from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.domain.documents import require_nonblank, require_valid_text
from app.domain.grounded_answers import UUID_PATTERN

DocumentId = Annotated[str, Field(pattern=UUID_PATTERN)]


class AnswerRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)
    question: str = Field(
        description="Nonblank UTF-8, no U+0000, at most 384 encoded bytes."
    )
    primary_document_id: DocumentId
    additional_document_ids: list[DocumentId] = Field(
        default=[], max_length=5, description="Counted before deduplication."
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        require_valid_text(require_nonblank(value))
        if len(value.encode()) > 384:
            raise ValueError("question_too_large")
        return value


class Stage(BaseModel):
    stage: Literal["preparing", "planning", "generating"]


class ToolStarted(BaseModel):
    tool: Literal["get_source_excerpt"] = "get_source_excerpt"


class ToolCompleted(ToolStarted):
    outcome: Literal["success", "unavailable"]


class FinalAnswer(BaseModel):
    status: Literal["answered", "insufficient_evidence"]
    text: str
    cited_document_ids: tuple[UUID, ...]
    reasoning: str
    missing_information: tuple[str, ...]


class AnswerError(BaseModel):
    code: str
