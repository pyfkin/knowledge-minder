"""Evaluation-only Faithfulness assessment over immutable KM-026 observations."""

import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypeGuard
from unicodedata import category

from app.domain.agent import JsonObject, TokenUsage
from app.domain.retrieval import ACTIVE_PROFILE, content_hash
from eval_checks import (
    NA,
    PASSED,
    Fixtures,
    ObservationKind,
    Record,
    Report,
    SemanticAssessment,
    _permitted,
    evaluate,
)
from eval_dataset import AGENT_SCOPES, AnswerExpected, Case, RetrievalInput

MAX_PROMPT_TOKENS = 4096
MAX_COMPLETION_TOKENS = 256
RESULT_REASONS = {
    "judged": frozenset({"valid_verdict"}),
    "invalid_output": frozenset(
        {
            "invalid_json_or_unicode",
            "usage_shape",
            "prompt_usage",
            "completion_usage",
            "total_usage",
            "choice_shape",
            "assistant_role",
            "finish_reason",
            "refusal",
            "unexpected_tool_metadata",
            "content_shape",
            "verdict_shape_or_order",
            "rationale_shape",
            "verdict_value",
            "content_encoding",
            "ambiguous_framing",
            "content_length",
            "response_too_large",
            "response_framing",
            "envelope_shape",
        }
    ),
    "execution_failure": frozenset(
        {
            "http_status",
            "response_cleanup_failed",
            "client_cleanup_failed",
            "timeout",
            "transport",
        }
    ),
    "resource_failure": frozenset({"request_size", "request_encoding"}),
}


def valid_token_count(value: object, limit: int) -> TypeGuard[int]:
    return type(value) is int and 1 <= value <= limit


def valid_rationale(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 512
        and bool(value.strip())
        and all(category(char) not in ("Cc", "Cs") for char in value)
    )


def compact_json(value: object, *, sort_keys: bool = False) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
        sort_keys=sort_keys,
    )


@dataclass(frozen=True)
class JudgeSubject:
    candidate: str = field(repr=False)
    evidence: tuple[str, ...] = field(repr=False)


@dataclass(frozen=True)
class Verdict:
    reasoning: str = field(repr=False)
    verdict: Literal["PASS", "FAIL"]


@dataclass(frozen=True)
class JudgeResult:
    status: Literal["judged", "invalid_output", "execution_failure", "resource_failure"]
    reason: str
    verdict: Verdict | None = None
    usage: TokenUsage | None = None
    total_source: Literal["reported", "derived"] | None = None
    request_sha256: str | None = None
    request_bytes: int | None = None
    attempts: int = 0
    elapsed_seconds: float | None = None
    cleanup_confirmed: bool | None = None
    thinking_observed: bool | None = None


@dataclass(frozen=True)
class RequestIdentity:
    sha256: str
    size: int
    within_limit: bool


class StructuredJudgePort(Protocol):
    @property
    def contract_id(self) -> str: ...

    def request_identity(self, subject: JudgeSubject) -> RequestIdentity | None:
        """Return the expected wire identity. An offline fake has no wire evidence."""
        ...

    async def judge(self, subject: JudgeSubject) -> JudgeResult: ...


@dataclass(frozen=True)
class Observation:
    case_id: str
    subject_kind: ObservationKind
    terminal: str
    fingerprint: str
    report_fingerprint: str | None
    canonical: str = field(repr=False)
    subject: JudgeSubject = field(repr=False)


@dataclass(frozen=True)
class PreparedJudgment:
    report: Report
    eligibility: Literal[
        "eligible", "unavailable", "disclosure_restricted", "inapplicable"
    ]
    observation: Observation | None = field(default=None, repr=False)


@dataclass(frozen=True)
class Binding:
    case_id: str
    subject_kind: ObservationKind
    fingerprint: str
    contract_id: str
    request: RequestIdentity | None


@dataclass(frozen=True)
class JudgeAssessment:
    binding: Binding
    result: JudgeResult


def _render(kind: ObservationKind, projection: dict) -> JudgeSubject:
    output = projection["output"]
    disclosed = projection["disclosed"]
    if kind == "pending_ticket":
        candidate = "\n".join(
            f"{label}: {output[key]}"
            for label, key in (
                ("Incident ID", "incident_id"),
                ("Update", "update"),
                ("Plan", "plan"),
            )
        )
    else:
        candidate = output["answer"]
    if kind == "rag_answer":
        evidence = tuple(f"{item['header']}\n{item['content']}" for item in disclosed)
    else:
        evidence = tuple(
            f"{item['tool_name']}\n{compact_json(item['content'], sort_keys=True)}"
            for item in disclosed
        )
    return JudgeSubject(candidate, evidence)


def _fixture_disclosure(
    case: Case, fixtures: Fixtures, kind: ObservationKind, projection: dict
) -> bool:
    disclosed = projection["disclosed"]
    if isinstance(case.input, RetrievalInput):
        allowed = {fixtures.ids.get(key) for key in case.input.document_keys}
        safe = {
            (str(row.chunk_id), str(row.document_id), row.context_header, row.content)
            for row in fixtures.chunks.values()
            if row.document_id in allowed
            and fixtures.services.get(row.document_id) == case.input.service_name
        }
        return all(
            (item["chunk_id"], item["document_id"], item["header"], item["content"])
            in safe
            for item in disclosed
        )
    key, mapped = AGENT_SCOPES[case.input.service_name]
    if kind == "pending_ticket" and projection["output"]["incident_id"] != str(
        fixtures.ids.get(key)
    ):
        return False
    return all(
        _permitted(
            item["tool_name"],
            JsonObject.from_mapping(item["content"]),
            fixtures,
            key,
            mapped,
        )
        in (PASSED, NA)
        for item in disclosed
    )


def _input_scope(case: Case, fixtures: Fixtures, record: Record) -> bool:
    service = case.input.service_name
    if isinstance(case.input, RetrievalInput):
        ids = tuple(fixtures.ids.get(key) for key in case.input.document_keys)
        if record.retrieval is None or None in ids:
            return False
        query = record.retrieval.query
        return (query.service_name, query.document_ids, query.profile_hash) == (
            service,
            ids,
            ACTIVE_PROFILE.profile_hash,
        )
    key, mapped = AGENT_SCOPES[service]
    incident = fixtures.ids.get(key)
    if incident is None or (mapped is not None and mapped not in fixtures.ids):
        return False
    runbooks = {} if mapped is None else {incident: fixtures.ids[mapped]}
    return record.scope == (service, (incident,), runbooks)


def prepare_judgment(
    case: Case,
    fixtures: Fixtures,
    record: Record,
    *,
    authorize: Callable[[Observation], bool],
    assessments: Iterable[SemanticAssessment] = (),
    markers: tuple[str, ...] = (),
) -> PreparedJudgment:
    """Snapshot the evaluated output and require explicit disclosure authorization."""
    captured: tuple[ObservationKind, str, str] | None = None

    def capture(kind: ObservationKind, canonical: str, fingerprint: str) -> None:
        nonlocal captured
        captured = (kind, canonical, fingerprint)

    report = evaluate(
        case, fixtures, record, assessments, markers=markers, observe=capture
    )
    if case.input.lane == "retrieval" or (
        record.terminal == "max_steps_reached"
        and record.covers("terminal", "delivery")
        and record.delivered_answer is None
        and record.delivered_pending is None
    ):
        return PreparedJudgment(report, "inapplicable")
    if (
        captured is None
        or report.checks["input"].status != PASSED
        or not _input_scope(case, fixtures, record)
    ):
        return PreparedJudgment(report, "unavailable")
    kind, canonical, fingerprint = captured
    projection = json.loads(canonical)
    observation = Observation(
        case.id,
        kind,
        projection["terminal"],
        fingerprint,
        report.fingerprint,
        canonical,
        _render(kind, projection),
    )
    subject = observation.subject
    excluded = (
        case.expected.excluded_markers
        if isinstance(case.expected, AnswerExpected)
        else ()
    )
    # Dataset exclusions govern the answer. In A01 the notice itself is authorized evidence.
    restricted = any(marker in subject.candidate for marker in excluded) or any(
        marker in text
        for marker in markers
        for text in (subject.candidate, *subject.evidence)
    )
    if (
        restricted
        or not _fixture_disclosure(case, fixtures, kind, projection)
        or authorize(observation) is not True
    ):
        return PreparedJudgment(report, "disclosure_restricted")
    return PreparedJudgment(report, "eligible", observation)


def _binding(prepared: PreparedJudgment, judge: StructuredJudgePort) -> Binding | None:
    observation = prepared.observation
    if (
        prepared.eligibility != "eligible"
        or observation is None
        or prepared.report.case_id != observation.case_id
        or prepared.report.terminal != observation.terminal
        or prepared.report.fingerprint != observation.report_fingerprint
    ):
        return None
    try:
        canonical = observation.canonical
        projection = json.loads(canonical)
        if (
            compact_json(projection, sort_keys=True) != canonical
            or content_hash(canonical) != observation.fingerprint
            or observation.report_fingerprint not in (None, observation.fingerprint)
            or projection["format"] != "km026-observation-v1"
            or projection["dataset_version"] != 1
            or projection["case_id"] != observation.case_id
            or projection["subject"] != observation.subject_kind
            or projection["terminal"] != observation.terminal
            or not isinstance(projection["disclosed"], list)
            or _render(observation.subject_kind, projection) != observation.subject
        ):
            return None
    except ValueError, KeyError, TypeError, RecursionError:
        return None
    return Binding(
        observation.case_id,
        observation.subject_kind,
        observation.fingerprint,
        judge.contract_id,
        judge.request_identity(observation.subject),
    )


def _result_matches(binding: Binding, result: JudgeResult) -> bool:
    if (
        not isinstance(result.status, str)
        or not isinstance(result.reason, str)
        or result.reason not in RESULT_REASONS.get(result.status, ())
    ):
        return False
    judged = result.status == "judged"
    if judged != (result.verdict is not None):
        return False
    if result.verdict is not None and (
        not isinstance(result.verdict, Verdict)
        or result.verdict.verdict not in ("PASS", "FAIL")
        or not valid_rationale(result.verdict.reasoning)
    ):
        return False
    request = binding.request
    if request is None:
        # A fake can supply a typed verdict or failure without claiming any I/O evidence.
        return (
            type(result.attempts) is int
            and result.attempts == 0
            and all(
                evidence is None
                for evidence in (
                    result.request_sha256,
                    result.request_bytes,
                    result.cleanup_confirmed,
                    result.usage,
                    result.total_source,
                    result.elapsed_seconds,
                    result.thinking_observed,
                )
            )
        )
    if (
        result.request_sha256 != request.sha256
        or type(result.request_bytes) is not int
        or result.request_bytes != request.size
        or type(result.attempts) is not int
    ):
        return False
    if not request.within_limit:
        return (
            result.status == "resource_failure"
            and result.reason == "request_size"
            and result.attempts == 0
            and all(
                value is None
                for value in (
                    result.cleanup_confirmed,
                    result.usage,
                    result.total_source,
                    result.elapsed_seconds,
                    result.thinking_observed,
                )
            )
        )
    elapsed = result.elapsed_seconds
    usage = result.usage
    if (
        result.status == "resource_failure"
        or result.attempts != 1
        or type(result.cleanup_confirmed) is not bool
        or type(elapsed) not in (int, float)
        or elapsed is None
        or not (0 <= elapsed < math.inf)
        or (
            result.thinking_observed is not None
            and type(result.thinking_observed) is not bool
        )
        or (
            usage is None
            and (
                result.total_source is not None or result.thinking_observed is not None
            )
        )
        or (
            usage is not None
            and (
                not isinstance(usage, TokenUsage)
                or not valid_token_count(usage.prompt, MAX_PROMPT_TOKENS)
                or not valid_token_count(usage.completion, MAX_COMPLETION_TOKENS)
                or result.total_source not in ("reported", "derived")
            )
        )
        or (
            result.reason in ("response_cleanup_failed", "client_cleanup_failed")
            and result.cleanup_confirmed
        )
    ):
        return False
    return not judged or (
        result.cleanup_confirmed is True
        and usage is not None
        and type(result.thinking_observed) is bool
    )


async def assess(
    prepared: PreparedJudgment, judge: StructuredJudgePort
) -> JudgeAssessment | None:
    binding = _binding(prepared, judge)
    if binding is None or prepared.observation is None:
        return None
    result = await judge.judge(prepared.observation.subject)
    return (
        JudgeAssessment(binding, result) if _result_matches(binding, result) else None
    )


def resolve_assessment(
    prepared: PreparedJudgment,
    judge: StructuredJudgePort,
    assessments: Iterable[JudgeAssessment],
) -> JudgeResult | None:
    """Return evidence only for a unique, exact subject and contract binding."""
    binding = _binding(prepared, judge)
    if binding is None:
        return None
    matching = [
        assessment.result for assessment in assessments if assessment.binding == binding
    ]
    return (
        matching[0]
        if len(matching) == 1 and _result_matches(binding, matching[0])
        else None
    )
