import json
from dataclasses import dataclass
from typing import Literal, NoReturn, Protocol
from uuid import UUID

from app.domain.documents import require_nonblank, require_valid_text


@dataclass(frozen=True)
class DocumentExcerpt:
    document_id: UUID
    text: str


UUID_PATTERN = (
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


@dataclass(frozen=True)
class SourceOffer:
    document_id: UUID
    title: str


@dataclass(frozen=True)
class SourcePlanningContext:
    question: str
    excerpts: tuple[DocumentExcerpt, ...]
    offers: tuple[SourceOffer, ...]


@dataclass(frozen=True)
class ToolCallProposal:
    call_id: str
    name: str
    arguments_json: str


@dataclass(frozen=True)
class ToolError:
    code: Literal[
        "unknown_tool", "invalid_arguments", "source_not_allowed", "source_unavailable"
    ]


@dataclass(frozen=True)
class ToolExchange:
    proposal: ToolCallProposal
    result: DocumentExcerpt | ToolError


class GroundedSourcePlanner(Protocol):
    async def select_source(
        self, *, context: SourcePlanningContext
    ) -> ToolCallProposal | None: ...


@dataclass(frozen=True)
class GroundedAnswerContext:
    question: str
    excerpts: tuple[DocumentExcerpt, ...]
    tool_exchange: ToolExchange | None = None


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


class SourceRetrievalFailed(GroundedAnswerError):
    pass


class PrimarySourceNotFound(GroundedAnswerError):
    pass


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
    validate_answer_fields(
        status=candidate.status,
        text=candidate.text,
        cited_ids=candidate.cited_document_ids,
        evidence_ids={excerpt.document_id for excerpt in context.excerpts},
        reasoning=candidate.reasoning,
        missing=candidate.missing_information,
    )


def validate_answer_fields(
    *,
    status: str,
    text: str,
    cited_ids: tuple[UUID, ...],
    evidence_ids: set[UUID],
    reasoning: str,
    missing: tuple[str, ...],
) -> None:
    citations = set(cited_ids)
    if len(citations) != len(cited_ids) or not citations <= evidence_ids:
        raise GroundedAnswerValidationError("invalid_citations")

    if status == "answered":
        valid_status = bool(citations) and not missing
    else:
        valid_status = (
            status == "insufficient_evidence" and bool(missing) and not citations
        )
    if not valid_status or len(citations) > 3 or len(missing) > 3:
        raise GroundedAnswerValidationError("invalid_invariants")

    for value, limit in (
        (text, 1600),
        (reasoning, 400),
        *((item, 200) for item in missing),
    ):
        if len(value) > limit:
            raise GroundedAnswerValidationError("invalid_invariants")
        try:
            require_valid_text(require_nonblank(value))
        except ValueError:
            raise GroundedAnswerValidationError("invalid_invariants") from None


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_key")
        result[key] = value
    return result


def _reject_constant(_value: str) -> NoReturn:
    raise ValueError("invalid_constant")


def decode_strict_json(value: bytes | str) -> object:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return json.loads(
        value, object_pairs_hook=_unique_object, parse_constant=_reject_constant
    )
