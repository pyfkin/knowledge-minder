from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, field_validator


class DocumentCreate(BaseModel):
    title: str
    content: str
    source_url: str | None = None

    @field_validator("title", "content")
    @classmethod
    def require_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must contain a non-whitespace character")
        return value

    @field_validator("title", "content", "source_url")
    @classmethod
    def require_valid_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "\x00" in value:
            raise ValueError("must not contain U+0000")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("must be encodable as UTF-8") from None
        return value


class DocumentResponse(BaseModel):
    id: UUID
    title: str
    content: str
    source_url: str | None
    created_at: datetime
    updated_at: datetime
