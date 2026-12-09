from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, field_validator

from app.domain import documents


class DocumentCreate(BaseModel):
    title: str
    content: str
    source_url: str | None = None

    @field_validator("title", "content")
    @classmethod
    def require_nonblank(cls, value: str) -> str:
        return documents.require_nonblank(value)

    @field_validator("title", "content", "source_url")
    @classmethod
    def require_valid_text(cls, value: str | None) -> str | None:
        return documents.require_valid_text(value)


class DocumentResponse(BaseModel):
    id: UUID
    title: str
    content: str
    source_url: str | None
    created_at: datetime
    updated_at: datetime
