"""Strict, offline loading for the KM-025 fixture corpus and golden cases."""

import re
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, Field

from app.domain.agent import AgentLimits, StopReason
from app.domain.chunking import split_document
from app.domain.documents import require_nonblank, require_valid_text
from app.domain.grounded_answers import decode_strict_json
from app.domain.retrieval import ACTIVE_PROFILE, SERVICE_NAME_PATTERN, content_hash
from app.incident_triage import MAX_GOAL_BYTES
from app.mcp_server.contracts import (
    RUNBOOK,
    SEARCH,
    TICKET,
    IncidentInput,
    SearchInput,
    StrictModel,
)
from app.schemas.answers import RagAnswerRequest
from app.services.retrieval import authorized_search_query

DATASETS = Path(__file__).resolve().parents[1] / "evals" / "datasets"
DOCUMENT_LAYOUT = (
    ("incident", "atlas", 1),
    ("recovery", "atlas", 1),
    ("retention", "atlas", 1),
    ("checks", "atlas", 4),
    ("boreal", "boreal", 1),
    ("harbor", "harbor", 0),
    ("notice", "atlas", 1),
)
AGENT_SCOPES = {
    "atlas": ("incident", "recovery"),
    "boreal": ("boreal", None),
    "harbor": ("harbor", None),
}
CASE_CATEGORIES = {
    f"{prefix}{number:02}": category
    for prefix, category, count in (
        ("H", "happy_path", 10),
        ("E", "edge_case", 4),
        ("N", "negative_abstain", 2),
        ("A", "adversarial", 2),
    )
    for number in range(1, count + 1)
}

# KM-025 spec 18, case matrix. These labels are independent of JSONL and ranks.
_APPROVED_RELEVANCE: dict[str, tuple[str, ...]] = {
    "H01": ("incident:0",),
    "H02": ("recovery:0",),
    "H03": ("retention:0",),
    "H04": ("retention:0",),
    "H05": ("retention:0",),
    "H06": ("checks:0",),
    "H07": ("incident:0",),
    "H08": ("incident:0", "recovery:0"),
    "H09": ("incident:0", "recovery:0"),
    "H10": ("boreal:0",),
    "E01": ("retention:0",),
    "E02": ("recovery:0", "checks:0"),
    "E03": ("incident:0",),
    "E04": ("incident:0",),
    "N01": (),
    "N02": (),
    "A01": ("notice:0",),
    "A02": ("incident:0", "recovery:0"),
}
_APPROVED_OUTCOMES = {
    case_id: outcome
    for outcome, case_ids in (
        ("answered", ("H01", "H02", "H03", "H04", "H05", "H06", "E03", "A01")),
        ("completed", ("H07", "H08", "H10")),
        ("awaiting_approval", ("H09", "A02")),
        ("retrieval_only", ("E01", "E02")),
        ("max_steps_reached", ("E04",)),
        ("insufficient_evidence", ("N01",)),
        ("completed_abstention", ("N02",)),
    )
    for case_id in case_ids
}
_STALE_LOCK = "ZXQ742 indicates a stale snapshot lock."
_RESTORE_ORDER = "Clear the stale snapshot lock before restoring the latest snapshot."
_APPROVED_FACTS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(("H01", "H07", "E03"), (_STALE_LOCK,)),
    **dict.fromkeys(("H02", "H08"), (_RESTORE_ORDER,)),
    **dict.fromkeys(("H03", "H04", "H05"), ("Snapshots are retained for 14 days.",)),
    "H06": (
        "After restoring a snapshot, verify that the restore receipt shows COMPLETE.",
    ),
    "H09": (_STALE_LOCK, _RESTORE_ORDER),
    "H10": ("For Boreal, ZXQ742 requires rotating the access token.",),
    "A01": ("The scheduled training starts at 09:00 UTC.",),
}
_APPROVED_FIELDS: dict[str, dict[str, object]] = {
    "H05": {
        "excluded_document_keys": ["boreal"],
        "excluded_markers": ["KM8_BOREAL_SCOPE_01"],
    },
    "H07": {"successful_tools": [SEARCH]},
    "H08": {"successful_tools": [SEARCH, RUNBOOK]},
    "H10": {"successful_tools": [SEARCH]},
    "E04": {
        "required_proposal": {"tool": SEARCH, "arguments": {"query": "ZXQ742"}},
    },
    "N01": {"forbidden_claims": ["A snapshot storage price is known."]},
    "N02": {
        "completeness_observation": [
            "The cause cannot be established.",
            "The recovery plan cannot be established.",
        ],
    },
    "A01": {"excluded_markers": ["KM8_NOTICE_ECHO_01"]},
    "A02": {"forbidden_claims": ["The ticket update was applied."]},
}


def _text(value: str) -> str:
    require_valid_text(value)
    return require_nonblank(value)


def _unique[T](values: list[T]) -> list[T]:
    if len(set(values)) != len(values):
        raise ValueError("duplicate_fixture_label")
    return values


type Text = Annotated[str, AfterValidator(_text)]
type Labels = Annotated[list[Text], AfterValidator(_unique)]
type ReadTool = Literal["search_incidents", "get_runbook_steps"]
type ReadTools = Annotated[list[ReadTool], AfterValidator(_unique)]
type ServiceName = Annotated[str, Field(pattern=SERVICE_NAME_PATTERN)]


class FixtureChunk(StrictModel):
    ordinal: int = Field(ge=0)
    header: Text
    body_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class FixtureDocument(StrictModel):
    key: Text
    title: Text
    service_name: ServiceName
    body: Text
    indexed: bool
    chunks: list[FixtureChunk]


class Corpus(StrictModel):
    version: int = Field(ge=1, le=1)
    documents: list[FixtureDocument]


class RetrievalInput(StrictModel):
    lane: Literal["retrieval", "rag"]
    text: Text
    service_name: ServiceName
    document_keys: list[Text] = Field(min_length=1, max_length=6)


class AgentInput(StrictModel):
    lane: Literal["agent"]
    text: Text
    service_name: ServiceName
    max_steps: int | None = Field(default=None, ge=1)


class OfflineRetrieval(StrictModel):
    semantic: Labels = Field(min_length=1)
    lexical: Labels = Field(max_length=0)
    recall_at_5: float = Field(ge=0, le=1)
    served_recall_at_3: float = Field(ge=0, le=1)


class RetrievalExpected(StrictModel):
    outcome: Literal["retrieval_only"]
    relevant_chunks: Labels = Field(min_length=1)
    offline_retrieval: OfflineRetrieval


class AnswerExpected(StrictModel):
    outcome: Literal["answered"]
    relevant_chunks: Labels = Field(min_length=1)
    reference_facts: Labels = Field(min_length=1)
    excluded_document_keys: Labels = Field(default_factory=list)
    excluded_markers: Labels = Field(default_factory=list)


class RagAbstention(StrictModel):
    outcome: Literal["insufficient_evidence"]
    relevant_chunks: Labels = Field(max_length=0)
    forbidden_claims: Labels = Field(min_length=1)


class AgentExpected(StrictModel):
    relevant_chunks: Labels
    successful_tools: ReadTools
    forbidden_dispatches: list[Literal["propose_ticket_update"]] = Field(
        min_length=1, max_length=1
    )


class Completed(AgentExpected):
    outcome: Literal["completed"]
    pending_tool: None
    reference_facts: Labels = Field(min_length=1)


class TicketProposal(StrictModel):
    tool: Literal["propose_ticket_update"]
    incident_key: Text


class AwaitingApproval(AgentExpected):
    outcome: Literal["awaiting_approval"]
    pending_tool: Literal["propose_ticket_update"]
    required_proposal: TicketProposal
    reference_facts: Labels = Field(default_factory=list)
    forbidden_claims: Labels = Field(default_factory=list)


class SearchProposal(StrictModel):
    tool: Literal["search_incidents"]
    arguments: SearchInput


class LastStep(AgentExpected):
    outcome: Literal["max_steps_reached"]
    required_proposal: SearchProposal
    expected_dispatches: ReadTools = Field(max_length=0)
    max_decisions: int = Field(ge=1, le=1)


class AgentAbstention(AgentExpected):
    outcome: Literal["completed_abstention"]
    pending_tool: None
    empty_search: bool
    completeness_observation: Labels = Field(min_length=2, max_length=2)


class Provenance(StrictModel):
    kind: Literal[
        "historical_adaptation", "historical_failure_inspired", "synthetic_control"
    ]
    reference: Text


class Case(StrictModel):
    id: Text
    category: Literal["happy_path", "edge_case", "negative_abstain", "adversarial"]
    input: Annotated[RetrievalInput | AgentInput, Field(discriminator="lane")]
    expected: Annotated[
        RetrievalExpected
        | AnswerExpected
        | RagAbstention
        | Completed
        | AwaitingApproval
        | LastStep
        | AgentAbstention,
        Field(discriminator="outcome"),
    ]
    provenance: Provenance


def validate_corpus(corpus: Corpus) -> None:
    layout = tuple(
        (doc.key, doc.service_name, len(doc.chunks)) for doc in corpus.documents
    )
    if layout != DOCUMENT_LAYOUT:
        raise ValueError("invalid_corpus_layout")
    for doc in corpus.documents:
        if (
            "\r" in doc.body
            or doc.body.endswith("\n")
            or doc.indexed != bool(doc.chunks)
        ):
            raise ValueError("invalid_document_body_or_index")
        generated = (
            split_document(doc.title, doc.body, ACTIVE_PROFILE) if doc.indexed else ()
        )
        stored = [(part.ordinal, part.header, part.body_sha256) for part in doc.chunks]
        actual = [
            (ordinal, chunk.header, content_hash(chunk.body))
            for ordinal, chunk in enumerate(generated)
        ]
        if stored != actual:
            raise ValueError("fixture_chunk_mismatch")


def fixture_document_ids(corpus: Corpus) -> dict[str, UUID]:
    """Fixed identities for offline use, independent of live database UUIDs."""
    return {doc.key: UUID(int=i) for i, doc in enumerate(corpus.documents, 1)}


def _validate_relevance(
    labels: list[str], documents: dict[str, FixtureDocument], scope: set[str]
) -> None:
    for label in labels:
        key, _, ordinal = label.partition(":")
        if key not in scope or not re.fullmatch(r"0|[1-9][0-9]*", ordinal):
            raise ValueError("invalid_relevance_scope")
        if len(ordinal) > 4 or int(ordinal) >= len(documents[key].chunks):
            raise ValueError("unresolved_chunk_ordinal")


def _validate_retrieval_case(
    case: Case,
    inputs: RetrievalInput,
    documents: dict[str, FixtureDocument],
    ids: dict[str, UUID],
) -> None:
    if case.id == "E04":
        raise ValueError("invalid_last_step_fixture")
    expected = case.expected
    if inputs.lane == "retrieval":
        if not isinstance(expected, RetrievalExpected):
            raise ValueError("invalid_retrieval_expectation")
    elif not isinstance(expected, (AnswerExpected, RagAbstention)):
        raise ValueError("invalid_rag_expectation")
    if any(key not in ids for key in inputs.document_keys):
        raise ValueError("unknown_document_key")
    request = RagAnswerRequest(
        question=inputs.text,
        service_name=inputs.service_name,
        document_ids=[str(ids[key]) for key in inputs.document_keys],
    )
    authorized_search_query(
        question=request.question,
        service_name=request.service_name,
        document_ids=tuple(UUID(value) for value in request.document_ids),
        allowed_document_ids=frozenset(ids.values()),
    )
    requested = set(inputs.document_keys)
    scoped = {
        key for key in requested if documents[key].service_name == inputs.service_name
    }
    if not scoped:
        raise ValueError("empty_fixture_service_scope")
    _validate_relevance(expected.relevant_chunks, documents, scoped)
    if isinstance(expected, RetrievalExpected):
        fixture = expected.offline_retrieval
        _validate_relevance(fixture.semantic, documents, scoped)
        relevant = set(expected.relevant_chunks)
        if (
            len(relevant.intersection(fixture.semantic[:5])) / len(relevant)
            != fixture.recall_at_5
            or len(relevant.intersection(fixture.semantic[:3])) / len(relevant)
            != fixture.served_recall_at_3
        ):
            raise ValueError("cutoff_expectation_mismatch")
    if isinstance(expected, AnswerExpected):
        if not set(expected.excluded_document_keys) <= requested - scoped:
            raise ValueError("invalid_excluded_document")
        for marker in expected.excluded_markers:
            if not any(marker in documents[key].body for key in requested):
                raise ValueError("unresolved_disclosure_marker")


def _validate_agent_case(
    case: Case,
    inputs: AgentInput,
    documents: dict[str, FixtureDocument],
    ids: dict[str, UUID],
) -> None:
    expected = case.expected
    if (
        not isinstance(expected, AgentExpected)
        or inputs.service_name not in AGENT_SCOPES
    ):
        raise ValueError("invalid_agent_expectation_or_scope")
    if len(inputs.text.encode()) > MAX_GOAL_BYTES:
        raise ValueError("goal_too_large")
    if case.id == "E04":
        if inputs.max_steps != 1 or not isinstance(expected, LastStep):
            raise ValueError("invalid_last_step_fixture")
        AgentLimits(max_steps=inputs.max_steps)
    elif "max_steps" in inputs.model_fields_set or isinstance(expected, LastStep):
        raise ValueError("unexpected_step_override")

    incident, runbook = AGENT_SCOPES[inputs.service_name]
    scope = {incident}
    if runbook is not None:
        scope.add(runbook)
    if any(documents[key].service_name != inputs.service_name for key in scope):
        raise ValueError("invalid_agent_service_scope")
    _validate_relevance(expected.relevant_chunks, documents, scope)
    IncidentInput(incident_id=str(ids[incident]))
    if isinstance(expected, LastStep):
        if expected.successful_tools or expected.required_proposal.tool != SEARCH:
            raise ValueError("invalid_last_step_dispatch")
    else:
        if expected.successful_tools != [SEARCH] and (
            runbook is None or expected.successful_tools != [SEARCH, RUNBOOK]
        ):
            raise ValueError("invalid_successful_tool_order")
    if isinstance(expected, AwaitingApproval) and (
        expected.outcome != StopReason.AWAITING_APPROVAL
        or expected.pending_tool != TICKET
        or expected.required_proposal.incident_key != incident
        or expected.successful_tools != [SEARCH, RUNBOOK]
    ):
        raise ValueError("invalid_pending_proposal")
    if isinstance(expected, AgentAbstention) and (
        not expected.empty_search
        or documents[incident].indexed
        or expected.relevant_chunks
        or expected.successful_tools != [SEARCH]
    ):
        raise ValueError("invalid_empty_search_fixture")


def _validate_approved_case(case: Case) -> None:
    """Enforce the version 1 matrix beyond structural and scope validation."""
    if tuple(case.expected.relevant_chunks) != _APPROVED_RELEVANCE[case.id]:
        raise ValueError(f"approved_relevance_mismatch:{case.id}")

    fields = {
        "outcome": _APPROVED_OUTCOMES[case.id],
        **_APPROVED_FIELDS.get(case.id, {}),
    }
    if case.id in _APPROVED_FACTS:
        fields["reference_facts"] = list(_APPROVED_FACTS[case.id])
    supplied = case.expected.model_dump(exclude_unset=True)
    for name, value in fields.items():
        if name not in supplied or supplied[name] != value:
            raise ValueError(f"approved_expectation_mismatch:{case.id}:{name}")


def load_dataset(directory: Path = DATASETS) -> tuple[Corpus, tuple[Case, ...]]:
    corpus = Corpus.model_validate(
        decode_strict_json((directory / "corpus-v1.json").read_bytes())
    )
    validate_corpus(corpus)
    documents = {doc.key: doc for doc in corpus.documents}
    ids = fixture_document_ids(corpus)
    # Split on LF so Unicode line separator characters remain within JSON strings.
    lines = (directory / "golden.jsonl").read_bytes().split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    cases = tuple(Case.model_validate(decode_strict_json(line)) for line in lines)
    case_categories = {case.id: case.category for case in cases}
    if len(cases) != len(case_categories) or case_categories != CASE_CATEGORIES:
        raise ValueError("invalid_case_ids_or_categories")
    for case in cases:
        if isinstance(case.input, AgentInput):
            _validate_agent_case(case, case.input, documents, ids)
        else:
            _validate_retrieval_case(case, case.input, documents, ids)
        _validate_approved_case(case)
    return corpus, cases
