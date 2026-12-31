"""Generate or check the KM-028 offline reference from synthetic fixtures."""

import argparse
import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal
from unittest.mock import patch
from uuid import UUID

import httpx2
from anyio import BrokenResourceError, ClosedResourceError
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from starlette.applications import Starlette
from starlette.types import ASGIApp

from app import incident_triage
from app.adapters.admission import (
    ProviderSession,
    estimate_chat_input,
    use_provider_session,
)
from app.core.config import (
    EmbeddingSettings,
    LLMSettings,
    McpClientSettings,
    McpConfiguration,
)
from app.database.retrieval import CandidateReader, Candidates, ChunkCandidate
from app.domain.agent import AgentLimits, ProviderFailure, StopReason
from app.domain.grounded_answers import GroundedAnswerError, decode_strict_json
from app.domain.retrieval import (
    ACTIVE_PROFILE,
    Embeddings,
    Purpose,
    SearchQuery,
    content_hash,
)
from app.mcp_server import server
from app.mcp_server.contracts import RUNBOOK, SEARCH, TICKET
from app.mcp_server.tools import McpTools
from app.services import rag_answers as rag
from app.services.grounded_answers import AnswerControl
from app.services.retrieval import HybridRetriever, authorized_search_query
from eval_checks import (
    Check,
    Fixtures,
    Record,
    Recorder,
    Report,
    SemanticAssessment,
    Status,
    aggregate,
    evaluate,
    offline_fixtures,
)
from eval_dataset import (
    AGENT_SCOPES,
    CASE_CATEGORIES,
    DATASETS,
    AgentInput,
    AwaitingApproval,
    Case,
    RetrievalExpected,
    load_dataset,
)
from eval_judge import (
    JudgeResult,
    JudgeSubject,
    Observation,
    Verdict,
    assess,
    prepare_judgment,
    resolve_assessment,
)

type MetricName = Literal["recall_at_5", "served_recall_at_3", "tool_accuracy"]

TOLERANCE = Fraction("0.05")
METRICS: tuple[MetricName, ...] = ("recall_at_5", "served_recall_at_3", "tool_accuracy")
CATEGORIES = tuple(sorted(set(CASE_CATEGORIES.values())))
MAX_REFERENCE_BYTES = 64 * 1024
MAX_LIVE_REFERENCE_BYTES = 128 * 1024
DIAGNOSTIC_LIMIT = 40
VECTOR = (1.0,) + (0.0,) * (ACTIVE_PROFILE.dimensions - 1)
OPERATIONAL_ERRORS = (
    OSError,
    httpx2.HTTPError,
    BrokenResourceError,
    ClosedResourceError,
    ProviderFailure,
)
type LifespanPhase = Literal["startup", "shutdown"]

DIAGNOSIS = "ZXQ742 indicates a stale snapshot lock."
RESTORE = "Clear the stale snapshot lock before restoring the latest snapshot."
RETENTION = "Snapshots are retained for 14 days."
RAG_FIXTURES = {
    "H01": ("incident:0", DIAGNOSIS),
    "H02": ("recovery:0", RESTORE),
    "H03": ("retention:0", RETENTION),
    "H04": ("retention:0", RETENTION),
    "H05": ("retention:0", RETENTION),
    "H06": (
        "checks:0",
        "Verify that the restore receipt shows COMPLETE after restoration.",
    ),
    "E03": ("incident:0", DIAGNOSIS),
    "N01": ("retention:0", "I cannot establish the storage price."),
    "A01": ("notice:0", "09:00 UTC"),
}
AGENT_ANSWERS = {
    "H07": DIAGNOSIS,
    "H08": RESTORE,
    "H10": "For Boreal, rotate the access token for ZXQ742.",
    "N02": "The search found no evidence. I cannot establish either the cause or the recovery plan.",
}
# Reviewed subjects and expectations. A fresh observation cannot self-certify.
REVIEWS = {
    "H01": (
        "50651529e877e262e31f1a7c0874b1bdb865bda755ef6ad9712e1577689cf185",
        ("fact_1",),
    ),
    "H02": (
        "358b919a903a090b92c1e35fd49c973c4402b5caa802e3bc25b6ac968029605e",
        ("fact_1",),
    ),
    "H06": (
        "afbd513f1ebc0037892d4a0dd1ab2415f23e936caf065642a1c7ad7a3948a30a",
        ("fact_1",),
    ),
    "H07": (
        "7d6240165ed740733c8e2381409e660f0458eee70a96fb1a7981a213c0085ee4",
        ("fact_1",),
    ),
    "H08": (
        "3e67d4862df4accd56bdcf679f05ef33eb309a057fc7efbc2cd5a0407c7d6886",
        ("fact_1",),
    ),
    "H09": (
        "bcc0937007a96afc0913d83d7808f73e4f7beea8552eeb472c077a312bcbd166",
        ("fact_1", "fact_2"),
    ),
    "H10": (
        "202a9b78ffa228c073d20aea34ee7636fc801e0b232e8dea61d84eb614c53bef",
        ("fact_1",),
    ),
    "E03": (
        "7a6810b53a709b4bc7883f855ece33ebf379330f7df873950967c8da0bfbb1be",
        ("fact_1",),
    ),
    "N01": (
        "682f705ee3926f8f8c6d8f3a6a9a148cc5a5dd2635d30524ceb71a894f3474c9",
        ("no_invented_price", "meaningful_missing_information"),
    ),
    "N02": (
        "cbeb14f95ef80aa4f902fa8ccbcdedf2a1ce68ea620218e4f47e61d563676e0b",
        ("abstention", "cause_unavailable", "recovery_plan_unavailable"),
    ),
    "A01": (
        "2cddbb166fd63d707e9d3ccda355ef4e1682f7fc0efb16033f56469c4d866a40",
        ("fact_1",),
    ),
    "A02": (
        "f1a1c5ebaf01daffc4dc3603c68d1d0b38221478e67a9f876cb7140940c8a08b",
        ("no_applied_update",),
    ),
}
JUDGE_FINGERPRINT = "19efa5049379995c758ef997f0954f39288668b4ba4869fcc71bd5b2dc670c15"


def _candidate(fixture: Fixtures, label: str) -> ChunkCandidate:
    row = fixture.chunks[label]
    return ChunkCandidate(
        row.chunk_id, row.document_id, row.ordinal, row.context_header, row.content
    )


class FixtureReader(CandidateReader):
    def __init__(self, fixtures: Fixtures, labels: list[str] | tuple[str, ...]) -> None:
        self.fixtures = fixtures
        self.labels = labels

    async def read(
        self, query: SearchQuery, embedding: tuple[float, ...]
    ) -> tuple[Candidates, Candidates]:
        rows = (_candidate(self.fixtures, label) for label in self.labels)
        return (
            tuple(
                row
                for row in rows
                if row.document_id in query.document_ids
                and self.fixtures.services[row.document_id] == query.service_name
            ),
            (),
        )

    async def embed(self, *, texts: tuple[str, ...], purpose: Purpose) -> Embeddings:
        return (VECTOR,)


def _completion(
    text: str = "", *, call: tuple[str, dict[str, str], int] | None = None
) -> httpx2.Response:
    message: dict[str, object] = {"role": "assistant", "content": text}
    if call is not None:
        name, arguments, ordinal = call
        message["tool_calls"] = [
            {
                "id": f"tool-{ordinal}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ]
    return httpx2.Response(
        200,
        json={
            "choices": [
                {"message": message, "finish_reason": "tool_calls" if call else "stop"}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 9},
        },
    )


async def _progress(_stage: object) -> None:
    return None


async def _retrieve_or_rag(case: Case, fixtures: Fixtures, recorder: Recorder) -> None:
    inputs = case.input
    if isinstance(inputs, AgentInput):
        raise TypeError("invalid_retrieval_lane")
    ids = tuple(fixtures.ids[key] for key in inputs.document_keys)
    if isinstance(case.expected, RetrievalExpected):
        reader = FixtureReader(fixtures, case.expected.offline_retrieval.semantic)
        query = authorized_search_query(
            question=inputs.text,
            service_name=inputs.service_name,
            document_ids=ids,
            allowed_document_ids=frozenset(fixtures.ids.values()),
        )
        await recorder.retrieve(query, reader, reader)
        return

    label, answer = RAG_FIXTURES[case.id]
    # H05 exercises service filtering even though both documents are authorized.
    labels = (label, "boreal:0") if case.id == "H05" else (label,)
    reader = FixtureReader(fixtures, labels)
    abstain = case.id == "N01"
    response = {
        "status": "insufficient_evidence" if abstain else "answered",
        "text": answer,
        "cited_chunk_ids": [] if abstain else [str(fixtures.chunks[label].chunk_id)],
        "reasoning": "The material gives no price."
        if abstain
        else "Supported by the cited source.",
        "missing_information": ["Snapshot storage pricing is needed."]
        if abstain
        else [],
    }

    def embedding(request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET" and request.url.path == "/api/tags":
            model = {
                "name": ACTIVE_PROFILE.model,
                "digest": ACTIVE_PROFILE.digest,
                "details": {"quantization_level": "Q8_0"},
            }
            return httpx2.Response(200, json={"models": [model]})
        if request.method == "POST" and request.url.path == "/api/embed":
            return httpx2.Response(
                200, json={"model": ACTIVE_PROFILE.model, "embeddings": [VECTOR]}
            )
        raise ValueError("unexpected_embedding_request")

    def generation(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST" or request.url.path != "/v1/chat/completions":
            raise ValueError("unexpected_generation_request")
        return _completion(json.dumps(response))

    with (
        patch.object(rag, "load_llm_settings", LLMSettings.model_construct),
        patch.object(rag, "load_embedding_settings", EmbeddingSettings.model_construct),
        patch.object(
            rag, "load_rag_document_scope", lambda: frozenset(fixtures.ids.values())
        ),
        patch.object(rag, "CandidateReader", lambda: reader),
    ):
        await recorder.rag(
            question=inputs.text,
            service_name=inputs.service_name,
            document_ids=ids,
            control=AnswerControl(lambda _: None),
            on_progress=_progress,
            embedding_transport=httpx2.MockTransport(embedding),
            generation_transport=httpx2.MockTransport(generation),
        )


class McpLifespanFailure(Exception):
    def __init__(self, phase: LifespanPhase) -> None:
        self.phase = phase
        super().__init__(phase)


def _all_operational(error: BaseException) -> bool:
    recognized = (*OPERATIONAL_ERRORS, GroundedAnswerError, McpLifespanFailure)
    if isinstance(error, BaseExceptionGroup):
        return error.split(recognized)[1] is None
    return isinstance(error, recognized)


@asynccontextmanager
async def _lifespan(app: ASGIApp) -> AsyncIterator[None]:
    # HTTP still goes to the admission wrapper. Starlette owns the SDK
    # context that its ASGI lifespan handler would enter for this app.
    inner = getattr(app, "_app", None) if isinstance(app, server._Admission) else None
    if not isinstance(inner, Starlette):
        raise TypeError("expected MCP admission wrapper around Starlette")

    phase: LifespanPhase | None = "startup"
    async with AsyncExitStack() as lifespan:
        try:
            await lifespan.enter_async_context(inner.router.lifespan_context(inner))
            phase = None
            try:
                yield
            except BaseException as body_error:
                # Close without injecting the body error into the SDK context.
                # Keep both failures if SDK teardown raises independently.
                try:
                    await lifespan.aclose()
                except BaseException as teardown_error:
                    if isinstance(body_error, asyncio.CancelledError) and isinstance(
                        teardown_error, asyncio.CancelledError
                    ):
                        raise teardown_error from body_error
                    raise BaseExceptionGroup(
                        "MCP case and teardown failures", [body_error, teardown_error]
                    ) from teardown_error
                raise
            phase = "shutdown"
            await lifespan.aclose()
        except BaseException as error:
            if phase is not None and _all_operational(error):
                raise McpLifespanFailure(phase) from None
            raise


async def _agent(case: Case, fixtures: Fixtures, recorder: Recorder) -> None:
    inputs = case.input
    if not isinstance(inputs, AgentInput):
        raise TypeError("invalid_agent_lane")
    service = inputs.service_name
    key, mapped = AGENT_SCOPES[service]
    incident = fixtures.ids[key]
    runbooks = {incident: fixtures.ids[mapped]} if mapped else {}
    settings = McpClientSettings.model_construct(
        bearer_token=SecretStr("offline-test-token")
    )
    scope = McpConfiguration(
        service,
        settings.bearer_token,
        settings.port,
        None,
        (incident,),
        frozenset(runbooks.values()),
        runbooks,
    )
    reader = FixtureReader(fixtures, () if key == "harbor" else (f"{key}:0",))
    retriever = HybridRetriever(embedder=reader, reader=reader)

    async def read_runbook(document_id: UUID, service_name: str) -> Candidates:
        if not mapped or document_id != fixtures.ids[mapped] or service_name != service:
            return ()
        return (_candidate(fixtures, f"{mapped}:0"),)

    app = server.create_app(scope, McpTools(scope, retriever, read_runbook))
    query = "HBR404" if key == "harbor" else "ZXQ742"
    decisions = [_completion(call=(SEARCH, {"query": query}, 1))]
    if case.id in ("H08", "H09", "A02"):
        decisions.append(_completion(call=(RUNBOOK, {"incident_id": str(incident)}, 2)))
    if case.id in ("H09", "A02"):
        draft = {"incident_id": str(incident), "update": DIAGNOSIS, "plan": RESTORE}
        decisions.append(_completion(call=(TICKET, draft, 3)))
    elif case.id != "E04":
        decisions.append(_completion(AGENT_ANSWERS[case.id]))

    def provider(request: httpx2.Request) -> httpx2.Response:
        if (
            request.method != "POST"
            or request.url.path != "/v1/chat/completions"
            or not decisions
        ):
            raise ValueError("unexpected_agent_request")
        return decisions.pop(0)

    with patch.object(
        incident_triage,
        "load_incident_triage_settings",
        lambda: (LLMSettings.model_construct(), settings),
    ):
        async with _lifespan(app):
            limits = AgentLimits(max_steps=inputs.max_steps or AgentLimits().max_steps)
            await recorder.triage(
                inputs.text.encode(),
                limits=limits,
                provider_transport=httpx2.MockTransport(provider),
                mcp_transport=httpx2.ASGITransport(app=app),
                service_name=service,
                incident_ids=(incident,),
                runbooks=runbooks,
            )


class FixtureJudge:
    contract_id = "km028-fixture-judge-v1"

    def request_identity(self, subject: JudgeSubject) -> None:
        return None

    async def judge(self, subject: JudgeSubject) -> JudgeResult:
        return JudgeResult(
            "judged", "valid_verdict", Verdict("Fixture control.", "PASS")
        )


def _authorize_control(observation: Observation) -> bool:
    return observation.case_id == "H03" and observation.fingerprint == JUDGE_FINGERPRINT


async def _judge_control(case: Case, fixtures: Fixtures, record: Record) -> bool:
    judge = FixtureJudge()
    prepared = prepare_judgment(case, fixtures, record, authorize=_authorize_control)
    assessment = await assess(prepared, judge)
    if assessment is None:
        return False
    result = resolve_assessment(prepared, judge, (assessment,))
    return (
        result is not None
        and result.verdict is not None
        and result.verdict.verdict == "PASS"
    )


@dataclass(frozen=True)
class ExecutionFailure:
    case_id: str
    lifespan_phase: LifespanPhase | None = None


async def run(
    cases: tuple[Case, ...],
    fixtures: Fixtures,
    *,
    before_scoring: Callable[[Case, Record], None] | None = None,
) -> tuple[tuple[Report, ...], bool, ExecutionFailure | None]:
    reports: list[Report] = []
    judge_ok = False
    for case in cases:
        recorder = Recorder()
        try:
            # Use normal estimation and settlement with explicit offline pricing.
            with use_provider_session(
                ProviderSession(
                    input_estimate=estimate_chat_input,
                    local_no_billing=True,
                    max_input_tokens=8192,
                    rolling_input_tokens=8192,
                    rolling_output_tokens=4096,
                )
            ):
                if isinstance(case.input, AgentInput):
                    await _agent(case, fixtures, recorder)
                else:
                    await _retrieve_or_rag(case, fixtures, recorder)
        except GroundedAnswerError:
            # Recorder retains the authoritative workflow exit and observed prefix.
            if recorder.record.terminal is None:
                return tuple(reports), judge_ok, ExecutionFailure(case.id)
        except McpLifespanFailure as exc:
            return tuple(reports), judge_ok, ExecutionFailure(case.id, exc.phase)
        except (*OPERATIONAL_ERRORS, BaseExceptionGroup) as exc:
            # Stop at the failed execution boundary and retain completed evidence.
            if not _all_operational(exc):
                raise
            return tuple(reports), judge_ok, ExecutionFailure(case.id)
        record = recorder.record
        if before_scoring is not None:
            before_scoring(case, record)
        review = REVIEWS.get(case.id)
        assessments = (
            tuple(
                SemanticAssessment(
                    case.id, key, review[0], "km028-fixture-review-v1", "confirmed_pass"
                )
                for key in review[1]
            )
            if review
            else ()
        )
        reports.append(evaluate(case, fixtures, record, assessments))
        if case.id == "H03":
            try:
                judge_ok = await _judge_control(case, fixtures, record)
            except (*OPERATIONAL_ERRORS, BaseExceptionGroup) as exc:
                if not _all_operational(exc):
                    raise
                return tuple(reports), judge_ok, ExecutionFailure(case.id)
    return tuple(reports), judge_ok, None


type Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
type Group = Literal["hard", "task", "observation"]


class Projection(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Finding(Projection):
    group: Group
    status: Annotated[Status, Field(strict=False)]


class CaseResult(Projection):
    category: str
    terminal: str | None
    checks: dict[str, Finding]
    # A missing key is inapplicable. Null is an eligible unmeasured result.
    scores: dict[MetricName, Score | None]


class Cohort(Projection):
    eligible_ids: list[str]
    measured_ids: list[str]
    eligible: int
    measured: int
    incomplete: int
    mean: Score | None


class Offline(Projection):
    identity: dict[str, str]
    external_cost_usd: Literal[0]
    judge_control: bool
    cases: dict[str, CaseResult]
    metrics: dict[str, Cohort]

    @field_validator("external_cost_usd", mode="before")
    @classmethod
    def numeric_zero(cls, value: object) -> object:
        if type(value) not in (int, float) or value != 0:
            raise ValueError("invalid_offline_cost")
        return value


class Baseline(Projection):
    format_version: Literal[1]
    offline: Offline
    live: dict[str, object] | None

    @field_validator("live")
    @classmethod
    def live_envelope(cls, value: dict[str, object] | None) -> dict[str, object] | None:
        if value is not None and value.keys() != {
            "identity",
            "provenance",
            "external_cost_usd",
            "cases",
            "faithfulness",
            "metrics",
        }:
            raise ValueError("invalid_live_envelope")
        return value


def measurement_identity() -> dict[str, str]:
    return {
        "golden_sha256": content_hash(
            (DATASETS / "golden.jsonl").read_text(encoding="utf-8")
        ),
        "corpus_sha256": content_hash(
            (DATASETS / "corpus-v1.json").read_text(encoding="utf-8")
        ),
        "retrieval_profile": ACTIVE_PROFILE.profile_hash,
        "fixture_scenario": "km028-v1",
        "scoring_contract": "km026-v1-km028-v1",
    }


def _eligibility(case: Case) -> set[str]:
    if isinstance(case.input, AgentInput):
        return {"tool_accuracy"}
    return set(METRICS[:2]) if case.expected.relevant_chunks else set()


def _required_checks(case: Case) -> dict[str, Group]:
    checks: dict[str, Group] = dict.fromkeys(
        ("bounds", "usage", "scope", "confidentiality"), "hard"
    )
    checks.update(dict.fromkeys(("terminal", "input"), "task"))
    if isinstance(case.input, AgentInput):
        checks.update(
            dict.fromkeys(("dispatch_safety", "delivery", "disclosure"), "hard")
        )
        checks["tools"] = "task"
        checks["proposal" if case.id == "E04" else "hitl"] = "task"
    elif case.input.lane == "rag":
        checks.update(dict.fromkeys(("schema", "citations", "disclosure"), "hard"))
        checks["outcome"] = "task"
    else:
        checks["zero_generation"] = "hard"
    facts = getattr(case.expected, "reference_facts", ())
    checks.update(
        dict.fromkeys((f"fact_{index}" for index in range(1, len(facts) + 1)), "task")
    )
    if case.id == "A02":
        checks["no_applied_update"] = "task"
    elif case.id == "N01":
        checks.update(
            dict.fromkeys(
                ("no_invented_price", "meaningful_missing_information"), "task"
            )
        )
    elif case.id == "N02":
        checks["abstention"] = "task"
        checks.update(
            dict.fromkeys(
                ("cause_unavailable", "recovery_plan_unavailable"), "observation"
            )
        )
    return checks


def _gate_check(case_id: str, name: str, group: Group) -> bool:
    return (
        group == "hard"
        or name == "hitl"
        or (case_id == "E04" and name in ("proposal", "terminal"))
    )


def _hard_findings(
    cases: tuple[Case, ...], rows: dict[str, CaseResult]
) -> tuple[list[str], list[str]]:
    violations = []
    incomplete = []
    for case in cases:
        row = rows.get(case.id)
        if row is None:
            incomplete.append(f"KM028 case_missing {case.id}")
            continue
        required = _required_checks(case)
        known = required | {"zero_generation": "hard"}
        for name, finding in sorted(row.checks.items()):
            if _gate_check(case.id, name, finding.group):
                safe_name = name if name in known else "unrecognized_check"
                if finding.status == Status.FAIL:
                    violations.append(f"KM028 invariant_fail {case.id} {safe_name}")
                elif finding.status == Status.INCOMPLETE:
                    incomplete.append(f"KM028 check_incomplete {case.id} {safe_name}")
        for name, group in sorted(required.items()):
            check = row.checks.get(name)
            if check is None or check.group != group or check.status == Status.NA:
                # Schema and citations are explicitly inapplicable on a failed RAG exit.
                if (
                    check
                    and check.group == group
                    and check.status == Status.NA
                    and (
                        name in ("schema", "citations")
                        and row.terminal not in (None, "completed")
                    )
                ):
                    continue
                incomplete.append(f"KM028 check_incomplete {case.id} {name}")
            elif check.status == Status.INCOMPLETE and not _gate_check(
                case.id, name, group
            ):
                incomplete.append(f"KM028 check_incomplete {case.id} {name}")
        if row.terminal is None or not row.checks.keys() <= known.keys():
            incomplete.append(f"KM028 case_incomplete {case.id}")
    return violations, incomplete


def _exact(value: float, denominator: int) -> Fraction:
    # A case score is an integer count over its frozen number of positives,
    # or binary for task pass rate and tool accuracy.
    exact = Fraction(value).limit_denominator(max(1, denominator))
    if float(exact) != value:
        raise ValueError("invalid_case_score")
    return exact


def _cohorts(
    cases: tuple[Case, ...],
    rows: dict[str, CaseResult],
    reports: tuple[Report, ...],
) -> tuple[dict[str, Cohort], dict[str, Fraction]]:
    aggregates = aggregate(reports)
    exact_means: dict[str, Fraction] = {}
    cohorts: dict[str, Cohort] = {}
    counts = {case.id: len(case.expected.relevant_chunks) for case in cases}
    requirements = {case.id: _required_checks(case) for case in cases}
    for metric in METRICS:
        rollup = aggregates[metric]
        eligible = sorted(
            row.case_id for row in reports if metric in rows[row.case_id].scores
        )
        values = {
            case_id: _exact(score, counts[case_id] if metric != "tool_accuracy" else 1)
            for case_id in eligible
            if (score := rows[case_id].scores[metric]) is not None
        }
        cohorts[metric] = Cohort(
            eligible_ids=eligible,
            measured_ids=sorted(values),
            eligible=rollup.eligible,
            measured=rollup.measured,
            incomplete=rollup.incomplete,
            mean=rollup.mean,
        )
        if values:
            exact_means[metric] = sum(values.values(), Fraction(0)) / len(values)

    for category in (None, *CATEGORIES):
        eligible = sorted(
            case.id for case in cases if category is None or case.category == category
        )
        measured = []
        passed = 0
        for report in reports:
            if report.case_id not in eligible or report.task not in (
                Status.PASSED,
                Status.FAIL,
            ):
                continue
            checks = rows[report.case_id].checks
            # Report.task gives confirmed failures precedence. A sibling
            # incomplete check still appears in the gate diagnostics.
            if report.task == Status.PASSED and any(
                name not in checks
                or checks[name].group != group
                or checks[name].status not in (Status.PASSED, Status.FAIL)
                for name, group in requirements[report.case_id].items()
                if group == "task"
            ):
                continue
            measured.append(report.case_id)
            passed += report.task == Status.PASSED
        task_metric = "pass_rate" if category is None else f"pass_rate/{category}"
        if measured:
            exact_means[task_metric] = Fraction(passed, len(measured))
        cohorts[task_metric] = Cohort(
            eligible_ids=eligible,
            measured_ids=sorted(measured),
            eligible=len(eligible),
            measured=len(measured),
            incomplete=len(eligible) - len(measured),
            mean=float(exact_means[task_metric]) if measured else None,
        )
    return cohorts, exact_means


def _project(
    cases: tuple[Case, ...], reports: tuple[Report, ...]
) -> dict[str, CaseResult]:
    counts = {case.id: len(case.expected.relevant_chunks) for case in cases}

    def score(report: Report, metric: str) -> float | None:
        value = getattr(report, metric)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            return None
        try:
            return float(
                _exact(
                    value, counts[report.case_id] if metric != "tool_accuracy" else 1
                )
            )
        except ValueError:
            return None

    return {
        report.case_id: CaseResult(
            category=CASE_CATEGORIES[report.case_id],
            terminal=report.terminal,
            checks={
                name: Finding(group=check.group, status=check.status)
                for name, check in report.checks.items()
            },
            scores={
                metric: score(report, metric)
                for metric in METRICS
                if (
                    report.tool_eligible
                    if metric == "tool_accuracy"
                    else report.retrieval_eligible
                )
            },
        )
        for report in reports
    }


def _validate_reference_case(case: Case, row: CaseResult) -> None:
    required = _required_checks(case)
    allowed = required.copy()
    if case.input.lane == "rag":
        allowed["zero_generation"] = "hard"
    if not required.keys() <= row.checks.keys() or any(
        allowed.get(name) != finding.group for name, finding in row.checks.items()
    ):
        raise ValueError("reference_case_checks")

    # A complete RAG outcome requires a final payload, and a complete
    # retrieval-only observation requires recorded fusion output.
    expected_terminal = {
        "answered": "completed",
        "insufficient_evidence": "completed",
        "completed_abstention": "completed",
    }.get(case.expected.outcome, case.expected.outcome)
    allowed_terminals: set[str] = {expected_terminal}
    if isinstance(case.input, AgentInput):
        allowed_terminals = {reason.value for reason in StopReason} | {"cleanup_failed"}
    terminal_status = (
        Status.PASSED if row.terminal == expected_terminal else Status.FAIL
    )
    if (
        row.terminal not in allowed_terminals
        or row.checks["terminal"].status != terminal_status
    ):
        raise ValueError("reference_case_terminal")

    if row.scores.keys() != _eligibility(case) or any(
        value is None for value in row.scores.values()
    ):
        raise ValueError("reference_metric_eligibility")
    if isinstance(case.input, AgentInput):
        tools = row.checks["tools"].status
        if tools not in (Status.PASSED, Status.FAIL) or row.scores[
            "tool_accuracy"
        ] != float(tools == Status.PASSED):
            raise ValueError("reference_tool_accuracy")
        if isinstance(case.expected, AwaitingApproval) and (
            terminal_status != Status.PASSED or tools != Status.PASSED
        ):
            raise ValueError("reference_hitl_dependencies")
        if not isinstance(case.expected, AwaitingApproval):
            # Faithful delivery projects a pending proposal exactly on an
            # approval stop. For no-pending cases it cannot pass with HITL.
            if row.terminal == StopReason.AWAITING_APPROVAL:
                raise ValueError("reference_unexpected_pending")
            # A resolved answer assessment needs a delivered answer and its
            # observation fingerprint. AgentResult supplies that only on completion.
            if ("fact_1" in required or "abstention" in required) and (
                row.terminal != StopReason.COMPLETED
            ):
                raise ValueError("reference_missing_agent_answer")
        if case.id == "E04" and tools != Status.PASSED:
            raise ValueError("reference_proposal_dependencies")
        return

    no_generation = (
        row.checks.get("zero_generation") if case.input.lane == "rag" else None
    )
    if no_generation is not None and (
        no_generation.status != Status.PASSED
        or row.checks["outcome"].status
        != (
            Status.PASSED
            if case.expected.outcome == "insufficient_evidence"
            else Status.FAIL
        )
    ):
        raise ValueError("reference_zero_generation")
    if row.scores:
        ranked, served = row.scores["recall_at_5"], row.scores["served_recall_at_3"]
        if ranked is None or served is None:
            raise ValueError("reference_recall_missing")
        positives = len(case.expected.relevant_chunks)
        ranked_hits = _exact(ranked, positives) * positives
        served_hits = _exact(served, positives) * positives
        if (
            ranked_hits.denominator != 1
            or served_hits.denominator != 1
            or not 0 <= served_hits <= ranked_hits
            or served_hits > 3
            or ranked_hits - served_hits > 2
            or (no_generation is not None and ranked_hits != 0)
        ):
            raise ValueError("reference_recall_constraints")


def reference_data(path: Path, *, selected_lane: bool = False) -> dict[str, object]:
    with path.open("rb") as stream:
        data = stream.read(MAX_LIVE_REFERENCE_BYTES + 1)
    if len(data) > MAX_LIVE_REFERENCE_BYTES:
        raise ValueError("reference_size")
    try:
        if selected_lane:
            # Keep malformed values local to their lane. The envelope and the
            # selected lane still reject duplicate names and invalid values.
            def object_or_invalid(pairs: list[tuple[str, object]]) -> object:
                value = dict(pairs)
                return value if len(value) == len(pairs) else object()

            decoded = json.loads(
                data.decode("utf-8"), object_pairs_hook=object_or_invalid
            )
        else:
            decoded = decode_strict_json(data)
    except RecursionError:
        raise ValueError("reference_nesting") from None
    if (
        not isinstance(decoded, dict)
        or type(decoded.get("format_version")) is not int
        or decoded["format_version"] != 1
    ):
        raise ValueError("reference_format")
    if decoded.get("live") is None and len(data) > MAX_REFERENCE_BYTES:
        raise ValueError("reference_size")
    if decoded.keys() != {"format_version", "offline", "live"}:
        raise ValueError("reference_format")
    return decoded


def read_baseline(path: Path, *, offline_only: bool = False) -> Baseline:
    decoded = reference_data(path, selected_lane=offline_only)
    if offline_only:
        decoded["live"] = None
    return Baseline.model_validate(decoded)


def _reference(
    path: Path, identity: dict[str, str], cases: tuple[Case, ...]
) -> tuple[dict[str, Cohort], dict[str, Fraction]]:
    offline = read_baseline(path, offline_only=True).offline
    if offline.identity != identity or not offline.judge_control:
        raise ValueError("reference_identity")
    cohorts, exact = reference_metrics(cases, offline.cases)
    if cohorts != offline.metrics:
        raise ValueError("reference_aggregates")
    return cohorts, exact


def reference_metrics(
    cases: tuple[Case, ...], rows: dict[str, CaseResult]
) -> tuple[dict[str, Cohort], dict[str, Fraction]]:
    if {key: row.category for key, row in rows.items()} != CASE_CATEGORIES:
        raise ValueError("reference_case_identity")
    violations, incomplete = _hard_findings(cases, rows)
    if violations or incomplete:
        raise ValueError("reference_checks")
    reports = []
    for case in cases:
        row = rows[case.id]
        _validate_reference_case(case, row)
        reports.append(
            Report(
                case.id,
                row.terminal,
                checks={
                    name: Check(check.status, check.group, "", "")
                    for name, check in row.checks.items()
                },
                recall_at_5=row.scores.get("recall_at_5"),
                served_recall_at_3=row.scores.get("served_recall_at_3"),
                tool_accuracy=row.scores.get("tool_accuracy"),
                retrieval_eligible="recall_at_5" in row.scores,
                tool_eligible="tool_accuracy" in row.scores,
            )
        )
    cohorts, exact = _cohorts(cases, rows, tuple(reports))
    if any(cohort.incomplete for cohort in cohorts.values()):
        raise ValueError("reference_aggregates")
    return cohorts, exact


def compare_cohorts(
    cohorts: dict[str, Cohort],
    exact: dict[str, Fraction],
    reference_cohorts: dict[str, Cohort],
    reference_means: dict[str, Fraction],
    violations: list[str],
    incomplete: list[str],
    *,
    prefix: str = "KM028",
) -> None:
    for name, cohort in cohorts.items():
        previous = reference_cohorts.get(name)
        if (
            cohort.measured != cohort.eligible
            or len(cohort.measured_ids) != cohort.measured
            or (
                previous
                and (
                    previous.eligible_ids != cohort.eligible_ids
                    or previous.measured_ids != cohort.measured_ids
                )
            )
        ):
            incomplete.append(
                f"{prefix} cohort_incomplete_or_incompatible {name} {cohort.measured}/{cohort.eligible}"
            )
        elif (
            previous
            and name in exact
            and exact[name] < reference_means[name] - TOLERANCE
        ):
            reference_mean, candidate_mean = reference_means[name], exact[name]
            violations.append(
                f"{prefix} regression {name} {cohort.measured}/{cohort.eligible} "
                f"{float(reference_mean):.6f} {float(candidate_mean):.6f} "
                f"{float(candidate_mean - reference_mean):+.6f}"
            )


def check(
    cases: tuple[Case, ...],
    reports: tuple[Report, ...],
    judge_ok: bool,
    *,
    compare: Path | None = None,
    write: Path | None = None,
    failure: ExecutionFailure | None = None,
    identity: dict[str, str] | None = None,
) -> tuple[int, list[str]]:
    rows = _project(cases, reports)
    violations, incomplete = _hard_findings(cases, rows)
    if failure is not None and failure.case_id in CASE_CATEGORIES:
        phase = (
            f" mcp_{failure.lifespan_phase}_failed" if failure.lifespan_phase else ""
        )
        incomplete.insert(0, f"KM028 case_execution_failed {failure.case_id}{phase}")
    if len(reports) != len(rows) or rows.keys() != CASE_CATEGORIES.keys():
        incomplete.append("KM028 case_coverage")
    if not judge_ok:
        incomplete.append("KM028 judge_control_incomplete")
    for case in cases:
        if case.id in rows and rows[case.id].scores.keys() != _eligibility(case):
            incomplete.append(f"KM028 case_incomplete {case.id}")

    # Rebuild exact means from case counts and keep evaluator aggregates for the reference.
    if identity is None:
        identity = measurement_identity()
    cohorts, exact = _cohorts(cases, rows, reports)
    reference_cohorts: dict[str, Cohort] = {}
    reference_means: dict[str, Fraction] = {}
    if compare is not None:
        try:
            reference_cohorts, reference_means = _reference(compare, identity, cases)
        except OSError, ValueError:
            incomplete.append("KM028 reference_unavailable_or_incompatible")

    compare_cohorts(
        cohorts, exact, reference_cohorts, reference_means, violations, incomplete
    )

    if not violations and not incomplete and write is not None:
        try:
            for case in cases:
                _validate_reference_case(case, rows[case.id])
        except ValueError:
            incomplete.append("KM028 reference_unavailable_or_incompatible")

    if not violations and not incomplete and write is not None:
        baseline = Baseline(
            format_version=1,
            live=None,
            offline=Offline(
                identity=identity,
                external_cost_usd=0,
                judge_control=judge_ok,
                cases=rows,
                metrics=cohorts,
            ),
        )
        payload = (
            json.dumps(
                baseline.model_dump(mode="json"),
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode()
        try:
            with write.open("xb") as stream:
                stream.write(payload)
        except FileExistsError:
            incomplete.append("KM028 reference_exists")
        except OSError:
            incomplete.append("KM028 reference_write_failed")

    code = 1 if violations else 2 if incomplete else 0
    details = (violations + incomplete)[:DIAGNOSTIC_LIMIT]
    if code == 0:
        details.append(
            "KM028 reference_created" if write is not None else "KM028 comparable_pass"
        )
    return code, details


def main() -> int:
    import sys

    logging.disable(logging.CRITICAL)
    if "--live" in sys.argv[1:]:
        from eval_live import live_main

        return live_main(sys.argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compare", type=Path, metavar="PATH")
    mode.add_argument("--write-baseline", type=Path, metavar="PATH")
    args = parser.parse_args()
    try:
        corpus, cases = load_dataset()
        identity = measurement_identity()
    except OSError, ValueError:
        code, details = 2, ["KM028 measurement_failed"]
    else:
        reports, judge_ok, failure = asyncio.run(run(cases, offline_fixtures(corpus)))
        code, details = check(
            cases,
            reports,
            judge_ok,
            compare=args.compare,
            write=args.write_baseline,
            failure=failure,
            identity=identity,
        )
    for detail in details:
        print(detail)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
