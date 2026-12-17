from dataclasses import dataclass
from uuid import UUID

from app.domain.retrieval import RetrievedChunk


@dataclass(frozen=True)
class RagContext:
    question: str
    chunks: tuple[RetrievedChunk, ...]


@dataclass(frozen=True)
class ChunkCitation:
    chunk_id: UUID
    document_id: UUID


@dataclass(frozen=True)
class RagAnswer:
    answer: str
    citations: tuple[ChunkCitation, ...]
    insufficient_evidence: bool
    reasoning: str
    missing_information: tuple[str, ...]
