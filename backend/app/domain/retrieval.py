import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Literal, Protocol
from uuid import UUID

from app.domain.documents import require_nonblank, require_valid_text

SERVICE_NAME_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,63}$"


def _text(value: str, cap: int, *, blank: bool = False) -> None:
    if type(value) is not str or len(value) > cap:
        raise ValueError("invalid_text")
    require_valid_text(value)
    if not blank:
        require_nonblank(value)
    if len(value.encode()) > cap:
        raise ValueError("text_too_long")


def _hash(value: str) -> None:
    if type(value) is not str or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("invalid_hash")


@dataclass(frozen=True)
class SearchQuery:
    text: str
    service_name: str
    document_ids: tuple[UUID, ...]
    profile_hash: str
    limit: int = 3

    def __post_init__(self) -> None:
        _text(self.text, 384)
        _hash(self.profile_hash)
        if type(self.service_name) is not str or not re.fullmatch(
            SERVICE_NAME_PATTERN, self.service_name
        ):
            raise ValueError("invalid_service")
        ids = self.document_ids
        if (
            type(ids) is not tuple
            or not 1 <= len(ids) <= 6
            or any(type(i) is not UUID for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("invalid_scope")
        if type(self.limit) is not int or not 1 <= self.limit <= 3:
            raise ValueError("invalid_limit")


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: UUID
    document_id: UUID
    ordinal: int
    context_header: str
    content: str
    score: float

    def __post_init__(self) -> None:
        if type(self.chunk_id) is not UUID or type(self.document_id) is not UUID:
            raise ValueError("invalid_id")
        if type(self.ordinal) is not int or self.ordinal < 0:
            raise ValueError("invalid_ordinal")
        if (
            type(self.score) is not float
            or not math.isfinite(self.score)
            or self.score <= 0
        ):
            raise ValueError("invalid_score")
        _text(self.context_header, 128, blank=True)
        _text(self.content, 768)


type Purpose = Literal["document", "query"]
type Embeddings = tuple[tuple[float, ...], ...]


class EmbeddingPort(Protocol):
    async def embed(
        self, *, texts: tuple[str, ...], purpose: Purpose
    ) -> Embeddings: ...


class RetrieverPort(Protocol):
    async def retrieve(self, *, query: SearchQuery) -> tuple[RetrievedChunk, ...]: ...


def content_hash(content: str) -> str:
    require_valid_text(content)
    return hashlib.sha256(content.encode()).hexdigest()


def _fingerprint(fields: dict[str, object]) -> str:
    return content_hash(
        json.dumps(fields, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


@dataclass(frozen=True)
class EmbeddingProfile:
    provider: str = "ollama/api/embed"
    model: str = "qwen3-embedding:0.6b-q8_0"
    digest: str = "ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d"
    dimensions: int = 1024
    query_prefix: str = (
        "Instruct: Given a question, retrieve the passage that answers it.\nQuery:"
    )
    document_format: str = "header-lf-body-v1"
    chunking: str = "sections-v1-768-96"
    header: str = "title-path-v1-128"
    normalization: str = "provider-l2-v1"

    @property
    def profile_hash(self) -> str:
        return _fingerprint(asdict(self))

    def format_document(self, header: str, body: str) -> str:
        if self.document_format != "header-lf-body-v1":
            raise ValueError("unsupported_document_format")
        _text(header, 128, blank=True)
        _text(body, 768)
        return header + "\n" + body if header else body

    def inputs(self, texts: tuple[str, ...], purpose: Purpose) -> tuple[str, ...]:
        if (
            type(purpose) is not str
            or purpose not in ("query", "document")
            or type(texts) is not tuple
            or not 1 <= len(texts) <= 4
        ):
            raise ValueError("invalid_batch")
        for text in texts:
            _text(text, 384 if purpose == "query" else 897)
        if purpose == "query":
            return tuple(self.query_prefix + text for text in texts)
        return texts

    def index_fingerprint(self, title: str, content_hash: str) -> str:
        require_valid_text(title)
        _hash(content_hash)
        return _fingerprint(
            {
                "title": title,
                "content_hash": content_hash,
                "profile_hash": self.profile_hash,
            }
        )


ACTIVE_PROFILE = EmbeddingProfile()
