from dataclasses import dataclass
from typing import Literal, Protocol
from uuid import UUID

from app.domain.documents import require_nonblank, require_valid_text


@dataclass(frozen=True)
class DocumentExcerpt:
    document_id: UUID
    text: str


@dataclass(frozen=True)
class GroundedAnswerContext:
    question: str
    excerpts: tuple[DocumentExcerpt, ...]


@dataclass(frozen=True)
class GroundedAnswerCandidate:
    status: Literal["answered", "insufficient_evidence"]
    text: str
    cited_document_ids: tuple[UUID, ...]
    reasoning: str
    missing_information: tuple[str, ...]


class GroundedAnswerGenerator(Protocol):
    async def generate(
        self, *, context: GroundedAnswerContext
    ) -> GroundedAnswerCandidate: ...


class GroundedAnswerError(Exception):
    """A safe, provider-independent outcome."""


class AnswerInputInvalid(GroundedAnswerError):
    pass


class AnswerConfigurationInvalid(GroundedAnswerError):
    pass


class AnswerInputTooLarge(GroundedAnswerError):
    pass


class ProviderRequestFailed(GroundedAnswerError):
    pass


class ProviderBudgetExceeded(GroundedAnswerError):
    pass


class AnswerDeadlineExceeded(GroundedAnswerError):
    pass


class ProviderProtocolError(GroundedAnswerError):
    pass


class AnswerRefused(GroundedAnswerError):
    pass


class AnswerTruncated(GroundedAnswerError):
    pass


class ToolPolicyViolation(GroundedAnswerError):
    pass


type ValidationReason = Literal[
    "invalid_json", "invalid_schema", "invalid_invariants", "invalid_citations"
]


class GroundedAnswerValidationError(GroundedAnswerError):
    def __init__(self, reason: ValidationReason) -> None:
        super().__init__(reason)
        self.reason = reason


class AnswerValidationExhausted(GroundedAnswerValidationError):
    pass


def validate_grounded_answer(
    candidate: GroundedAnswerCandidate, *, context: GroundedAnswerContext
) -> None:
    citations = set(candidate.cited_document_ids)
    if len(citations) != len(candidate.cited_document_ids) or not citations <= {
        excerpt.document_id for excerpt in context.excerpts
    }:
        raise GroundedAnswerValidationError("invalid_citations")

    missing = candidate.missing_information
    if candidate.status == "answered":
        valid_status = bool(citations) and not missing
    else:
        valid_status = candidate.status == "insufficient_evidence" and (
            bool(missing) and not citations
        )
    if not valid_status or len(citations) > 3 or len(missing) > 3:
        raise GroundedAnswerValidationError("invalid_invariants")

    for value, limit in (
        (candidate.text, 1600),
        (candidate.reasoning, 400),
        *((item, 200) for item in missing),
    ):
        if len(value) > limit:
            raise GroundedAnswerValidationError("invalid_invariants")
        try:
            require_valid_text(require_nonblank(value))
        except ValueError:
            raise GroundedAnswerValidationError("invalid_invariants") from None
