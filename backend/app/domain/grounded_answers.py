from dataclasses import dataclass
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True)
class DocumentExcerpt:
    document_id: UUID
    text: str


@dataclass(frozen=True)
class GroundedAnswerCandidate:
    """Untrusted answer text and document IDs proposed by a generator."""

    text: str
    cited_document_ids: tuple[UUID, ...]


class GroundedAnswerGenerator(Protocol):
    async def generate(
        self,
        *,
        question: str,
        excerpts: tuple[DocumentExcerpt, ...],
    ) -> GroundedAnswerCandidate: ...
