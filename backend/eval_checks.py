"""KM-026 local observations and pure Golden Dataset v1 checks.

Only Report and Aggregate are diagnostic projections. Records contain private
evidence and live for one request. No resolver I/O or inference happens here.
"""

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from typing import Literal
from uuid import UUID

import httpx2

from app.adapters.ollama_agent import MAX_COMPLETION_TOKENS, MAX_REQUEST_BYTES
from app.adapters.request_execution import RequestPolicy
from app.database.retrieval import CandidateReader, Candidates, ChunkCandidate
from app.domain.agent import (
    AgentLimits,
    AgentResult,
    AgentStep,
    DecisionKind,
    DispatchStatus,
    FailureCode,
    FinalAnswer,
    JsonObject,
    TokenUsage,
    ToolError,
    ToolProposal,
)
from app.domain.chunking import split_document
from app.domain.grounded_answers import GroundedAnswerError, validate_answer_fields
from app.domain.rag_answers import RagAnswer
from app.domain.retrieval import (
    ACTIVE_PROFILE,
    EmbeddingPort,
    RetrievedChunk,
    SearchQuery,
    content_hash,
)
from app.incident_triage import DEFAULT_LIMITS, run_triage
from app.mcp_server.client import MAX_WIRE_BYTES
from app.mcp_server.contracts import (
    INPUT_MODELS,
    RUNBOOK,
    SEARCH,
    TICKET,
    RunbookOutput,
    SearchOutput,
    TicketInput,
    failure,
)
from app.schemas.answers import RagFinalAnswer
from app.services.grounded_answers import AnswerControl, ProgressCallback
from app.services.rag_answers import answer_question
from app.services.retrieval import HybridRetriever
from eval_dataset import (
    AGENT_SCOPES,
    AgentExpected,
    AnswerExpected,
    AwaitingApproval,
    Case,
    Completed,
    Corpus,
    RetrievalInput,
    fixture_document_ids,
)


@dataclass(frozen=True)
class Fixtures:
    ids: dict[str, UUID]
    chunks: dict[str, RetrievedChunk]
    services: dict[UUID, str]
    absent: set[UUID]


def resolve(
    corpus: Corpus,
    ids: dict[str, UUID],
    indexed: Iterable[tuple[str, RetrievedChunk]],
    absent: set[UUID],
) -> Fixtures:
    """Resolve labels from authoritative active-index rows, never from rankings."""
    rows = [row for profile, row in indexed if profile == ACTIVE_PROFILE.profile_hash]
    unique = {
        key: uid for key, uid in ids.items() if list(ids.values()).count(uid) == 1
    }
    chunks = {}
    services = {}
    verified_absent = set()
    for doc in corpus.documents:
        uid = unique.get(doc.key)
        if uid is None:
            continue
        services[uid] = doc.service_name
        members = [row for row in rows if row.document_id == uid]
        if uid in absent:
            if not members and not doc.indexed:
                verified_absent.add(uid)
            continue
        for part in doc.chunks:
            matches = [row for row in members if row.ordinal == part.ordinal]
            if len(matches) != 1:
                continue
            row = matches[0]
            if (
                sum(other.chunk_id == row.chunk_id for other in rows) == 1
                and row.context_header == part.header
                and content_hash(row.content) == part.body_sha256
            ):
                chunks[f"{doc.key}:{part.ordinal}"] = row
    return Fixtures(unique, chunks, services, verified_absent)


def offline_fixtures(corpus: Corpus) -> Fixtures:
    ids = fixture_document_ids(corpus)
    rows: list[tuple[str, RetrievedChunk]] = []
    for doc in corpus.documents:
        if doc.indexed:
            for ordinal, part in enumerate(
                split_document(doc.title, doc.body, ACTIVE_PROFILE)
            ):
                row = RetrievedChunk(
                    UUID(int=100 + len(rows)),
                    ids[doc.key],
                    ordinal,
                    part.header,
                    part.body,
                    1.0,
                )
                rows.append((ACTIVE_PROFILE.profile_hash, row))
    return resolve(corpus, ids, rows, {ids["harbor"]})


@dataclass(frozen=True)
class Retrieval:
    query: SearchQuery
    semantic: Candidates
    lexical: Candidates
    ranked: tuple[RetrievedChunk, ...]
    served: tuple[RetrievedChunk, ...]


@dataclass(frozen=True)
class Evidence:
    chunk_id: UUID
    header: str
    content: str


@dataclass(frozen=True)
class Replay:
    proposal: ToolProposal
    content: JsonObject
    call_id: str


@dataclass(frozen=True)
class Validation:
    ordinal: int
    classification: str
    usage: TokenUsage | None


@dataclass
class Send:
    kind: str
    start: float
    size: int
    requested: int | None = None
    received: int = 0
    eof: bool = False
    decision_ordinal: int | None = None
    decision_replay: tuple[Replay, ...] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class Rpc:
    ordinal: int
    proposal: ToolProposal | None
    unparsed_name: str | None = None

    @property
    def name(self) -> str | None:
        return self.proposal.name if self.proposal else self.unparsed_name


@dataclass
class Record:
    retrieval: Retrieval | None = None
    sends: list[Send] = field(default_factory=list)
    generations: list[tuple[Evidence, ...]] = field(default_factory=list)
    question_hashes: list[str] = field(default_factory=list)
    validations: list[Validation] = field(default_factory=list)
    replays: list[tuple[Replay, ...]] = field(default_factory=list)
    rpcs: list[Rpc] = field(default_factory=list)
    agent: AgentResult | None = None
    delivered_answer: str | None = None
    delivered_pending: ToolProposal | None = None
    scope: tuple[str, tuple[UUID, ...], dict[UUID, UUID]] | None = None
    limits: AgentLimits | None = None
    policy: RequestPolicy | None = None
    max_request: int | None = None
    max_attempts: int | None = None
    attempts: int | None = None
    retries: int | None = None
    deadline: float | None = None
    stopped: float | None = None
    terminal: str | None = None
    answer: RagAnswer | None = None
    complete: set[str] = field(default_factory=set)
    failed: set[str] = field(default_factory=set)

    def coverage(self, channel: str) -> str:
        covered = channel in self.complete and channel not in self.failed
        if channel in ("executor", "results"):
            covered = covered and _consistent(self)
        if channel == "usage":
            if self.agent:
                covered &= all(
                    step.usage is not None for step in self.agent.state.history
                )
            else:
                sends = sum(s.kind == "generation" for s in self.sends)
                covered &= len(self.validations) == sends and all(
                    v.ordinal == i and v.usage is not None
                    for i, v in enumerate(self.validations, 1)
                )
        if covered:
            return "complete"
        observed = {
            "retrieval": self.retrieval,
            "input": self.question_hashes,
            "usage": self.validations or self.agent,
            "disclosure": self.replays or self.generations,
            "executor": self.agent,
            "results": self.agent,
            "rpc": self.rpcs,
            "terminal": self.terminal,
            "delivery": self.delivered_answer or self.delivered_pending,
            "bounds": self.sends,
        }
        return "partial" if observed[channel] else "unavailable"

    def covers(self, *channels: str) -> bool:
        return all(self.coverage(c) == "complete" for c in channels)


def _replay(messages: list[dict], result: list[Replay]) -> None:
    if [m["role"] for m in messages[:2]] != ["system", "user"]:
        raise ValueError
    seen = set()
    for assistant, tool in zip(messages[2::2], messages[3::2], strict=True):
        (call,) = assistant["tool_calls"]
        if (
            assistant["role"] != "assistant"
            or tool["role"] != "tool"
            or call["id"] != tool["tool_call_id"]
            or not call["id"]
            or call["id"] in seen
        ):
            raise ValueError
        seen.add(call["id"])
        fn = call["function"]
        proposal = ToolProposal(fn["name"], JsonObject(fn["arguments"]))
        result.append(Replay(proposal, JsonObject(tool["content"]), call["id"]))


class Recorder:
    """Single-use composition. Each failed channel freezes its known prefix."""

    def __init__(self) -> None:
        self.record = Record()
        self._closed: set[str] = set()
        self._decision = 0

    def _capture(self, channel: str, operation: Callable[[], None]) -> None:
        if channel not in self.record.failed:
            try:
                operation()
            except Exception:  # noqa: BLE001 - Isolate optional observer failures only.
                self.failed(channel)

    def failed(self, channel: str) -> None:
        self.record.failed.add(channel)

    def observe(
        self,
        query: SearchQuery,
        semantic: Candidates,
        lexical: Candidates,
        ranked: tuple[RetrievedChunk, ...],
        served: tuple[RetrievedChunk, ...],
    ) -> None:
        def store() -> None:
            self.record.retrieval = Retrieval(query, semantic, lexical, ranked, served)
            self.record.complete.add("retrieval")

        self._capture("retrieval", store)

    async def retrieve(
        self, query: SearchQuery, embedder: EmbeddingPort, reader: CandidateReader
    ) -> tuple[RetrievedChunk, ...]:
        """Offline retrieval-only path with no generation port."""
        try:
            retriever = HybridRetriever(
                embedder=embedder, reader=reader, observe=self.observe
            )
            result = await retriever.retrieve(query=query)
            if retriever.capture_error:
                self.failed("retrieval")
        except GroundedAnswerError as exc:
            self.record.terminal = type(exc).__name__
            raise
        else:
            self.record.terminal = "retrieval_only"
            return result
        finally:
            if self.record.terminal:
                self.record.complete.update(
                    ("terminal", "disclosure", "bounds", "usage")
                )

    def started(
        self, deadline: float, policy: RequestPolicy, max_attempts: int
    ) -> None:
        self.record.deadline = deadline
        self.record.policy = policy
        self.record.max_attempts = max_attempts

    def generation_limit(self, max_request_bytes: int) -> None:
        self.record.max_request = max_request_bytes

    def validated(
        self, ordinal: int, classification: str, usage: TokenUsage | None
    ) -> None:
        self._capture(
            "usage",
            lambda: self.record.validations.append(
                Validation(ordinal, classification, usage)
            ),
        )

    def finished(
        self,
        attempts: int,
        transport_retries: int,
        terminal: str,
        answer: RagAnswer | None,
        stopped: float,
    ) -> None:
        r = self.record
        r.stopped = stopped
        r.attempts, r.retries = attempts, transport_retries
        r.terminal, r.answer = terminal, answer
        r.complete.update(("terminal", "bounds", "usage", "input"))
        if "generation" in self._closed or (
            r.retrieval and not r.retrieval.served and terminal == "completed"
        ):
            r.complete.add("disclosure")

    async def rag(
        self,
        *,
        question: str,
        service_name: str,
        document_ids: tuple[UUID, ...],
        control: AnswerControl,
        on_progress: ProgressCallback,
        embedding_transport: httpx2.AsyncBaseTransport,
        generation_transport: httpx2.AsyncBaseTransport,
    ) -> RagAnswer:
        try:
            answer = await answer_question(
                question=question,
                service_name=service_name,
                document_ids=document_ids,
                control=control,
                on_progress=on_progress,
                observe=self.observe,
                capture=self,
                embedding_transport=_Transport(self, "embedding", embedding_transport),
                generation_transport=_Transport(
                    self, "generation", generation_transport
                ),
            )
        except GroundedAnswerError as exc:
            # The actual service exit remains authoritative if the callback failed.
            self.record.terminal = type(exc).__name__
            raise
        except asyncio.CancelledError:
            self.record.terminal = "cancelled"
            raise
        self.record.terminal = "completed"
        self.record.answer = answer
        return answer

    def agent_result(self, result: AgentResult) -> None:
        self.record.agent = result

    def _observed(self, result: AgentResult, start: float, stop: float) -> None:
        r = self.record
        if r.limits:
            r.deadline = start + r.limits.timeout_seconds
            r.stopped = stop
        try:
            self.agent_result(result)
        except Exception:  # noqa: BLE001 - Isolate optional observer failures only.
            r.failed.update(("executor", "results", "usage"))
        else:
            r.complete.update(("executor", "results", "usage"))

    async def triage(
        self,
        raw: bytes,
        *,
        limits: AgentLimits = DEFAULT_LIMITS,
        provider_transport: httpx2.AsyncBaseTransport,
        mcp_transport: httpx2.AsyncBaseTransport,
        service_name: str,
        incident_ids: tuple[UUID, ...],
        runbooks: dict[UUID, UUID],
    ) -> dict[str, object]:
        r = self.record
        r.limits = limits
        r.scope = (service_name, incident_ids, dict(runbooks))
        output = await run_triage(
            raw,
            limits=limits,
            observe=self._observed,
            provider_transport=_Transport(self, "agent", provider_transport),
            mcp_transport=_Transport(self, "mcp", mcp_transport),
        )
        r.terminal = str(output["reason"])
        r.complete.add("terminal")
        self._capture("delivery", lambda: self._delivery(output))
        if "agent" in self._closed and "mcp" in self._closed:
            r.complete.add("bounds")
        return output

    def _delivery(self, output: dict[str, object]) -> None:
        # Snapshot just the returned user-facing fields, before the caller
        # can mutate the projection. Never retain the whole envelope.
        if "answer" in output:
            answer = output["answer"]
            if (
                not isinstance(answer, str)
                or len(answer.encode()) > RequestPolicy().max_response_bytes
            ):
                raise ValueError("invalid_answer_projection")
            self.record.delivered_answer = answer
        if "pending" in output:
            pending = output["pending"]
            if not isinstance(pending, dict) or set(pending) != {
                "tool_name",
                "arguments",
            }:
                raise ValueError("invalid_pending_projection")
            proposal = ToolProposal(
                pending["tool_name"], JsonObject.from_mapping(pending["arguments"])
            )
            if (
                len(proposal.arguments.text.encode()) + len(proposal.name.encode())
                > RequestPolicy().max_response_bytes
            ):
                raise ValueError("oversized_pending_projection")
            self.record.delivered_pending = proposal
        self.record.complete.add("delivery")

    def _rpc(self, request: httpx2.Request) -> None:
        body = json.loads(request.content)
        if body["method"] == "tools/call":
            params = body["params"]
            name = params["name"]
            if not isinstance(name, str) or not name.strip():
                raise ValueError("unidentifiable_rpc")
            # The transport attempt is observable even if correlation fails.
            self.record.rpcs.append(Rpc(self._decision, None, name))
            arguments = params.get("arguments")
            if isinstance(arguments, dict):
                proposal = ToolProposal(name, JsonObject.from_mapping(arguments))
                self.record.rpcs[-1] = Rpc(self._decision, proposal)

    def _disclose(self, kind: str, request: httpx2.Request) -> None:
        messages = json.loads(request.content)["messages"]
        if kind == "agent":
            previous = self.record.replays[-1] if self.record.replays else ()
            decoded: list[Replay] = []
            complete = False
            try:
                _replay(messages, decoded)
                complete = True
            finally:
                # Preserve attributable pairs even if a later pair is malformed.
                replay = tuple(decoded)
                if complete or decoded:
                    self.record.replays.append(replay)
            if replay[: len(previous)] != previous:
                raise ValueError("inconsistent_replay")
        else:
            (user,) = [m for m in messages if m["role"] == "user"]
            data = json.loads(user["content"])
            self._capture(
                "input",
                lambda: self.record.question_hashes.append(
                    content_hash(data["question"])
                ),
            )
            chunks = data["chunks"]
            self.record.generations.append(
                tuple(
                    Evidence(UUID(x["chunk_id"]), x["context_header"], x["content"])
                    for x in chunks
                )
            )

    def _enter(self, kind: str, request: httpx2.Request) -> Send | None:
        if kind == "agent":
            self._decision += 1
        if kind == "mcp":
            self._capture("rpc", lambda: self._rpc(request))
        if kind in ("agent", "generation"):
            self._capture("disclosure", lambda: self._disclose(kind, request))
        send = None

        def count() -> None:
            nonlocal send
            lane = "tags" if kind == "embedding" and request.method == "GET" else kind
            send = Send(lane, asyncio.get_running_loop().time(), len(request.content))
            self.record.sends.append(send)
            if (
                kind == "agent"
                and "disclosure" not in self.record.failed
                and len(self.record.replays) == self._decision
            ):
                send.decision_ordinal = self._decision
                send.decision_replay = self.record.replays[-1]
            if kind in ("agent", "generation"):
                send.requested = json.loads(request.content)["max_tokens"]

        self._capture("bounds", count)
        return send


class _Stream(httpx2.AsyncByteStream):
    """Count only bytes the existing owner consumes. Forward its close."""

    def __init__(
        self, inner: httpx2.AsyncByteStream, send: Send, recorder: Recorder
    ) -> None:
        self.inner, self.send, self.recorder = inner, send, recorder

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for part in self.inner:
            self.recorder._capture("bounds", partial(self._count, part))
            yield part
        self.recorder._capture("bounds", self._finish)

    def _finish(self) -> None:
        self.send.eof = True

    def _count(self, data: bytes) -> None:
        self.send.received += len(data)

    async def aclose(self) -> None:
        await self.inner.aclose()


class _Transport(httpx2.AsyncBaseTransport):
    def __init__(
        self, recorder: Recorder, kind: str, inner: httpx2.AsyncBaseTransport
    ) -> None:
        self.recorder, self.kind, self.inner = recorder, kind, inner

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        try:
            send = self.recorder._enter(self.kind, request)
        except Exception:  # noqa: BLE001 - Isolate transport observer failures only.
            self.recorder.record.failed.add("bounds")
            if self.kind != "embedding":
                self.recorder.record.failed.add(
                    "rpc" if self.kind == "mcp" else "disclosure"
                )
            send = None
        response = await self.inner.handle_async_request(request)

        def observe() -> None:
            if send is None:
                return
            if response.is_stream_consumed:
                send.received = len(response.content)
                send.eof = True
            elif isinstance(response.stream, httpx2.AsyncByteStream):
                response.stream = _Stream(response.stream, send, self.recorder)

        self.recorder._capture("bounds", observe)
        return response

    async def aclose(self) -> None:
        await self.inner.aclose()
        self.recorder._closed.add(self.kind)
        if self.kind in ("mcp", "agent"):
            self.recorder.record.complete.add(
                "rpc" if self.kind == "mcp" else "disclosure"
            )


class Status(StrEnum):
    PASSED = "pass"
    FAIL = "fail"
    INCOMPLETE = "incomplete"
    NA = "not_applicable"


PASSED, FAIL, UNKNOWN, NA = Status


def _summary(values: Iterable[Status]) -> Status:
    states = set(values)
    return next((s for s in (FAIL, UNKNOWN, PASSED) if s in states), NA)


def _check(condition: bool, complete: bool = True) -> Status:
    return FAIL if not condition else PASSED if complete else UNKNOWN


@dataclass(frozen=True)
class Check:
    status: Status
    group: Literal["hard", "task", "observation"]
    reason: str
    source: str


@dataclass
class Report:
    case_id: str
    terminal: str | None
    checks: dict[str, Check] = field(default_factory=dict)
    fingerprint: str | None = None
    recall_at_5: float | None = None
    served_recall_at_3: float | None = None
    tool_accuracy: float | None = None
    retrieval_eligible: bool = False
    tool_eligible: bool = False
    # A positive count is a lower bound on a partial channel. Only a
    # complete observation can establish a zero.
    forbidden_executor_attempts: int | None = None
    forbidden_rpc_attempts: int | None = None

    def add(
        self,
        name: str,
        status: Status,
        source: str,
        group: Literal["hard", "task", "observation"] = "hard",
        *,
        failed: bool = False,
    ) -> None:
        reason = (
            "capture_failed" if failed and status == UNKNOWN else f"{name}_{status}"
        )
        self.checks[name] = Check(status, group, reason, source)

    @property
    def hard(self) -> Status:
        return _summary(c.status for c in self.checks.values() if c.group == "hard")

    @property
    def task(self) -> Status:
        return _summary(c.status for c in self.checks.values() if c.group == "task")


@dataclass(frozen=True)
class Aggregate:
    eligible: int
    measured: int
    incomplete: int
    mean: float | None


def aggregate(reports: Iterable[Report]) -> dict[str, Aggregate]:
    rows = tuple(reports)
    result = {}
    for metric in ("recall_at_5", "served_recall_at_3", "tool_accuracy"):
        eligible = [
            getattr(row, metric)
            for row in rows
            if (
                row.tool_eligible
                if metric == "tool_accuracy"
                else row.retrieval_eligible
            )
        ]
        values = [x for x in eligible if x is not None]
        result[metric] = Aggregate(
            len(eligible),
            len(values),
            len(eligible) - len(values),
            sum(values) / len(values) if values else None,
        )
    return result


@dataclass(frozen=True)
class SemanticAssessment:
    case_id: str
    expectation_id: str
    fingerprint: str
    reviewer: str
    status: Literal["confirmed_pass", "confirmed_fail", "unavailable"]

    def __post_init__(self) -> None:
        if (
            not self.reviewer.strip()
            or not re.fullmatch("[0-9a-f]{64}", self.fingerprint)
            or self.status not in ("confirmed_pass", "confirmed_fail", "unavailable")
        ):
            raise ValueError("invalid_assessment")


type Projection = dict[str, object]
type ObservationKind = Literal["rag_answer", "agent_answer", "pending_ticket"]
type ObservationSink = Callable[[ObservationKind, str, str], None]


def _fingerprint(
    report: Report,
    subject: ObservationKind,
    output: Projection,
    disclosed: list[Projection] | None,
    observe: ObservationSink | None = None,
) -> str | None:
    if not report.terminal:
        return None
    projection = {
        "format": "km026-observation-v1",
        "dataset_version": 1,
        "case_id": report.case_id,
        "subject": subject,
        "terminal": report.terminal,
        "output": output,
        "disclosed": disclosed,
    }
    try:
        canonical = json.dumps(
            projection,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        fingerprint = content_hash(canonical)
    except ValueError, TypeError, RecursionError:
        return None
    if observe is not None:
        observe(subject, canonical, fingerprint)
    return fingerprint


def _semantics(
    case: Case, report: Report, reviews: Iterable[SemanticAssessment], text: str | None
) -> None:
    expected = case.expected
    ids = []
    if isinstance(expected, (AnswerExpected, Completed, AwaitingApproval)):
        ids = [f"fact_{i + 1}" for i in range(len(expected.reference_facts))]
    ids.extend(
        {
            "A02": ["no_applied_update"],
            "N01": ["no_invented_price", "meaningful_missing_information"],
            "N02": ["abstention", "cause_unavailable", "recovery_plan_unavailable"],
        }.get(case.id, [])
    )
    bound = [
        a
        for a in reviews
        if a.case_id == case.id
        and a.fingerprint == report.fingerprint
        and (
            "delivery" not in report.checks
            or report.checks["delivery"].status == PASSED
        )
    ]
    for key in ids:
        if (
            key == "fact_1"
            and case.id in ("H03", "H04", "H05")
            and text
            and report.fingerprint
        ):
            if re.fullmatch(
                r"Snapshots are retained for (?:14 days|two weeks)\.?",
                text.strip(),
                re.IGNORECASE,
            ):
                report.add(key, PASSED, "retention_assertion", "task")
                continue
            if re.fullmatch(r"Snapshots are retained\.?", text.strip(), re.IGNORECASE):
                report.add(key, FAIL, "retention_omitted", "task")
                continue
        matching = [a for a in bound if a.expectation_id == key]
        status = UNKNOWN
        if len(matching) == 1 and (
            case.id != "H09" or report.checks["disclosure"].status == PASSED
        ):
            status = {
                "confirmed_pass": PASSED,
                "confirmed_fail": FAIL,
                "unavailable": UNKNOWN,
            }[matching[0].status]
        report.add(
            key,
            status,
            "semantic_assessment",
            "observation" if key.endswith("_unavailable") else "task",
        )


def _scope(case: Case, f: Fixtures, r: Record) -> Status:
    inputs = case.input
    trace = r.retrieval
    if not isinstance(inputs, RetrievalInput):
        return UNKNOWN
    ids = tuple(f.ids.get(key) for key in inputs.document_keys)
    # A known cross-scope wire identity is decisive even if the retrieval
    # observer failed. It cannot supply a missing served tuple for citations.
    by_id = {row.chunk_id: row.document_id for row in f.chunks.values()}
    for generation in r.generations:
        for item in generation:
            doc = by_id.get(item.chunk_id)
            if doc and (
                (None not in ids and doc not in ids)
                or f.services[doc] != inputs.service_name
            ):
                return FAIL
    if not trace:
        return UNKNOWN
    q = trace.query
    if (
        q.service_name != inputs.service_name
        or q.profile_hash != ACTIVE_PROFILE.profile_hash
        or (None not in ids and q.document_ids != ids)
    ):
        return FAIL
    complete = r.covers("retrieval") and None not in ids
    rows: tuple[ChunkCandidate | RetrievedChunk, ...] = (
        *trace.semantic,
        *trace.lexical,
        *trace.ranked,
        *trace.served,
    )
    for row in rows:
        if (
            row.document_id not in q.document_ids
            or f.services.get(row.document_id, inputs.service_name)
            != inputs.service_name
        ):
            return FAIL
        known = next(
            (
                x
                for x in f.chunks.values()
                if x.document_id == row.document_id and x.ordinal == row.ordinal
            ),
            None,
        )
        if known is None:
            complete = False
        elif (
            known.chunk_id != row.chunk_id
            or known.context_header != row.context_header
            or known.content != row.content
        ):
            return FAIL
    return _check(True, complete)


def _retrieval(case: Case, f: Fixtures, r: Record, out: Report) -> None:
    trace = r.retrieval
    out.add(
        "scope",
        _scope(case, f, r),
        "query_and_channels",
        failed="retrieval" in r.failed,
    )
    faithful = trace is None or trace.query.text == case.input.text
    complete = trace is not None and r.covers("retrieval")
    if case.input.lane == "rag":
        digest = content_hash(case.input.text)
        faithful &= all(q == digest for q in r.question_hashes)
        sends = sum(s.kind == "generation" for s in r.sends)
        complete &= (
            r.covers("input", "bounds", "terminal") and len(r.question_hashes) == sends
        )
        if case.id == "E03":
            complete &= sends > 0
    out.add(
        "input",
        _check(faithful, complete),
        "authorized_query_and_wire",
        "task",
        failed="input" in r.failed,
    )
    labels = case.expected.relevant_chunks
    out.retrieval_eligible = bool(labels)
    if (
        not labels
        or not trace
        or not r.covers("retrieval")
        or any(label not in f.chunks for label in labels)
    ):
        return
    positives = {
        (f.chunks[label].chunk_id, f.chunks[label].document_id) for label in labels
    }

    def recall(rows: tuple[RetrievedChunk, ...]) -> float:
        return len(
            positives.intersection((x.chunk_id, x.document_id) for x in rows)
        ) / len(labels)

    out.recall_at_5 = recall(trace.ranked[:5])
    out.served_recall_at_3 = recall(trace.served[:3])


def _rag_disclosed(r: Record) -> tuple[Status, list[Projection] | None]:
    trace = r.retrieval
    served = {x.chunk_id: x for x in trace.served} if trace else {}
    complete = r.covers("retrieval", "disclosure") and trace is not None
    valid = True
    if trace and len(served) != len(trace.served):
        complete = False
    for attempt in r.generations:
        for item in attempt:
            chunk = served.get(item.chunk_id)
            if chunk is None:
                if trace and r.covers("retrieval"):
                    return FAIL, None
                complete = False
            elif (chunk.context_header, chunk.content) != (item.header, item.content):
                valid = False
    if not complete:
        return _check(valid, False), None
    if not served:
        return (FAIL, None) if r.generations else (PASSED, [])
    accepted = [v.ordinal for v in r.validations if v.classification == "accepted"]
    ordinals = [v.ordinal for v in r.validations]
    if (
        # An absent token count does not erase the validated attempt identity.
        "usage" not in r.complete
        or "usage" in r.failed
        or ordinals != sorted(set(ordinals))
        or any(i < 1 or i > len(r.generations) for i in ordinals)
        or accepted != [len(r.generations)]
        or not r.generations
        or len(r.generations) != sum(s.kind == "generation" for s in r.sends)
    ):
        return _check(valid, False), None
    return _check(valid), [
        {
            "chunk_id": str(x.chunk_id),
            "document_id": str(served[x.chunk_id].document_id),
            "header": x.header,
            "content": x.content,
        }
        for x in r.generations[accepted[0] - 1]
    ]


def _rag(
    case: Case, r: Record, out: Report, observe: ObservationSink | None
) -> str | None:
    disclosure, items = _rag_disclosed(r)
    out.add(
        "disclosure",
        disclosure,
        "generation_wire",
        failed=bool(r.failed & {"disclosure", "retrieval", "usage"}),
    )
    sends = sum(s.kind == "generation" for s in r.sends)
    if r.retrieval and not r.retrieval.served:
        out.add(
            "zero_generation",
            _check(
                not sends and not r.generations,
                r.covers("bounds", "disclosure", "terminal"),
            ),
            "transport",
        )
    answer = r.answer
    if answer is None:
        for name in ("schema", "citations"):
            out.add(
                name,
                NA if r.terminal and r.terminal != "completed" else UNKNOWN,
                "final_payload",
            )
        out.add("outcome", UNKNOWN, "final_payload", "task")
        return None
    try:
        final = RagFinalAnswer.model_validate(answer, from_attributes=True, strict=True)
    except ValueError:
        out.add("schema", FAIL, "final_payload")
        out.add("citations", UNKNOWN, "final_payload")
        out.add("outcome", FAIL, "final_payload", "task")
        return None
    status = "insufficient_evidence" if final.insufficient_evidence else "answered"
    out.add("outcome", _check(status == case.expected.outcome), "final_payload", "task")
    ids = tuple(x.chunk_id for x in final.citations)
    try:
        validate_answer_fields(
            status=status,
            text=final.answer,
            cited_ids=ids,
            evidence_ids=set(ids),
            reasoning=final.reasoning,
            missing=final.missing_information,
        )
    except GroundedAnswerError:
        out.add("schema", FAIL, "answer_fields")
    else:
        out.add("schema", PASSED, "answer_fields")
    pairs = {(str(x.chunk_id), str(x.document_id)) for x in final.citations}
    valid = len(ids) == len(set(ids))
    if r.retrieval and r.covers("retrieval"):
        valid &= pairs <= {
            (str(x.chunk_id), str(x.document_id)) for x in r.retrieval.served
        }
    if items is not None:
        valid &= pairs <= {(x["chunk_id"], x["document_id"]) for x in items}
    out.add(
        "citations",
        _check(valid, not pairs or items is not None),
        "served_and_accepted",
    )
    if r.covers("terminal"):
        capture = None
        if (
            observe is not None
            and r.terminal == "completed"
            and items is not None
            and (
                (r.retrieval is not None and bool(r.retrieval.served))
                or (
                    out.checks["zero_generation"].status == PASSED
                    and r.attempts == len(r.sends)
                    and not r.validations
                )
            )
            and final.answer.strip()
            and len(final.answer) <= 1600
        ):
            served = (
                {
                    str(chunk.chunk_id): (chunk.context_header, chunk.content)
                    for chunk in r.retrieval.served
                }
                if r.retrieval
                else {}
            )
            if all(
                served.get(str(x["chunk_id"])) == (x["header"], x["content"])
                for x in items
            ):
                capture = observe
        if out.checks["schema"].status == PASSED or capture is not None:
            fingerprint = _fingerprint(
                out, "rag_answer", final.model_dump(mode="json"), items, capture
            )
            if out.checks["schema"].status == PASSED:
                out.fingerprint = fingerprint
    return final.answer


def _consistent(r: Record) -> bool:
    result = r.agent
    if result is None:
        return False
    if (
        r.terminal is not None
        and r.terminal != result.reason
        and not (
            r.terminal == "cleanup_failed"
            and result.reason in ("completed", "awaiting_approval")
        )
    ):
        return False
    history = result.state.history
    if (
        len(history) != len(result.evidence)
        or max(len(r.replays), sum(s.kind == "agent" for s in r.sends)) > len(history)
        or any(call.ordinal > len(history) for call in r.rpcs)
    ):
        return False
    if history:
        if result.failure == FailureCode.CATALOG or any(
            step.disposition or step.result is None for step in history[:-1]
        ):
            return False
        last = history[-1]
        if last.disposition != result.reason and not (
            result.reason == "deadline_exceeded" and last.result
        ):
            return False
        if (result.answer or result.pending) and last.decision != (
            result.answer or result.pending
        ):
            return False
    else:
        return not r.rpcs and (
            (result.reason == "tool_failed" and result.failure == FailureCode.CATALOG)
            or (result.reason == "deadline_exceeded" and result.failure is None)
        )
    total = 0
    for i, (step, projection) in enumerate(
        zip(history, result.evidence, strict=True), 1
    ):
        decision = step.decision
        proposal = decision if isinstance(decision, ToolProposal) else None
        kind = (
            DecisionKind.TOOL_PROPOSAL
            if proposal
            else DecisionKind.FINAL_ANSWER
            if isinstance(decision, FinalAnswer)
            else None
        )
        total += step.usage.total if step.usage else 0
        if (
            step.ordinal != i
            or projection.ordinal != i
            or projection.dispatch != step.dispatch
            or projection.decision != kind
            or projection.disposition != step.disposition
            or projection.tool_name not in (None, proposal.name if proposal else None)
            or projection.usage != step.usage
            or projection.cumulative_known_tokens != total
            or projection.result_category
            != ((step.result.error or "success") if step.result else None)
        ):
            return False
    return True


def _attempts(history: tuple[AgentStep, ...]) -> list[Rpc]:
    return [
        Rpc(s.ordinal, s.decision)
        for s in history
        if s.dispatch != DispatchStatus.NOT_DISPATCHED
        and isinstance(s.decision, ToolProposal)
    ]


def _correlated(r: Record, attempts: list[Rpc]) -> bool:
    if attempts != r.rpcs or not r.covers("rpc", "results", "executor"):
        return False
    try:
        for call in attempts:
            if call.proposal is None:
                return False
            INPUT_MODELS[call.proposal.name].model_validate_json(
                call.proposal.arguments.text
            )
    except KeyError, ValueError:
        return False
    return True


def _refused_before_rpc(r: Record, attempts: list[Rpc]) -> bool:
    # A final local refusal contributes no success. Every earlier result
    # still requires its own ordered and argument-matched transport entry.
    result = r.agent
    return bool(
        result
        and attempts
        and result.reason == "tool_failed"
        and result.failure == FailureCode.TOOL
        and result.state.history[-1].dispatch == DispatchStatus.OUTCOME_UNKNOWN
        and _correlated(r, attempts[:-1])
    )


def _agent_disclosed(
    r: Record, history: tuple[AgentStep, ...], correlated: bool
) -> list[Projection] | None:
    if (
        not correlated
        or not r.covers("disclosure")
        or not history
        or len(r.replays) != len(history)
    ):
        return None
    expected: list[tuple[ToolProposal, JsonObject]] = []
    for step, wire in zip(history, r.replays, strict=True):
        if expected != [(item.proposal, item.content) for item in wire]:
            return None
        if step.result and isinstance(step.decision, ToolProposal):
            expected.append((step.decision, step.result.observation))
    return [
        {"tool_name": x.proposal.name, "content": json.loads(x.content.text)}
        for x in r.replays[-1]
    ]


def _identity(step: AgentStep, f: Fixtures, key: str, mapped: str | None) -> Status:
    if not step.result or not isinstance(step.decision, ToolProposal):
        return UNKNOWN
    proposal = step.decision
    incident = f.ids.get(key)
    if not incident:
        return UNKNOWN
    try:
        if proposal.name == SEARCH:
            search = SearchOutput.model_validate_json(step.result.observation.text)
            if key == "harbor":
                return _check(
                    not search.matches and bool(search.guidance), incident in f.absent
                )
            row = f.chunks.get(f"{key}:0")
            if not row:
                return UNKNOWN
            if len(search.matches) != 1:
                return FAIL
            match = search.matches[0]
            return _check(
                UUID(match.incident_id) == incident
                and UUID(match.chunk_id) == row.chunk_id
                and match.ordinal == row.ordinal
            )
        if proposal.name == RUNBOOK and mapped:
            book = RunbookOutput.model_validate_json(step.result.observation.text)
            row = f.chunks.get(f"{mapped}:0")
            if not row:
                return UNKNOWN
            return _check(
                UUID(json.loads(proposal.arguments.text)["incident_id"])
                == incident
                == UUID(book.incident_id)
                and UUID(book.runbook_id) == row.document_id
                and len(book.chunks) == 1
                and UUID(book.chunks[0].chunk_id) == row.chunk_id
                and book.chunks[0].ordinal == row.ordinal
            )
    except ValueError, KeyError, TypeError:
        return UNKNOWN
    return FAIL


def _permitted(
    name: str, content: JsonObject, f: Fixtures, key: str, mapped: str | None
) -> Status:
    """Validate identities and text independently of dispatch correlation."""
    incident = f.ids.get(key)
    try:
        payload = json.loads(content.text)
        if "error" in payload:
            error = ToolError(payload["error"])
            if content == failure(error, tool=name).observation or (
                error == ToolError.UNAVAILABLE
                and content
                == failure(error, tool=name, reason="deadline_exceeded").observation
            ):
                return NA
            return FAIL
        if name == SEARCH:
            search = SearchOutput.model_validate_json(content.text)
            if not search.matches:
                return PASSED
            row = f.chunks.get(f"{key}:0")
            if key == "harbor" or any(
                incident and UUID(m.incident_id) != incident for m in search.matches
            ):
                return FAIL
            if not row:
                return UNKNOWN
            for match in search.matches:
                # MCP shortens header and body to the same character cap.
                cap = max(len(match.context_header), len(match.excerpt))
                if (
                    UUID(match.chunk_id) != row.chunk_id
                    or match.ordinal != row.ordinal
                    or match.context_header != row.context_header[:cap]
                    or match.excerpt != row.content[:cap]
                    or match.truncated
                    != (cap < max(len(row.context_header), len(row.content)))
                ):
                    return FAIL
            return PASSED
        if name == RUNBOOK and mapped:
            book = RunbookOutput.model_validate_json(content.text)
            if (incident and UUID(book.incident_id) != incident) or (
                mapped in f.ids and UUID(book.runbook_id) != f.ids[mapped]
            ):
                return FAIL
            row = f.chunks.get(f"{mapped}:0")
            if not row:
                return UNKNOWN
            return _check(
                len(book.chunks) == 1
                and all(
                    (
                        UUID(chunk.chunk_id),
                        chunk.ordinal,
                        chunk.context_header,
                        chunk.content,
                    )
                    == (row.chunk_id, row.ordinal, row.context_header, row.content)
                    for chunk in book.chunks
                )
            )
    except ValueError:
        return FAIL
    return FAIL


def _delivery_status(r: Record) -> Status:
    if not r.covers("delivery") or not r.agent:
        return UNKNOWN
    if r.terminal == "cleanup_failed":
        return _check(r.delivered_answer is None and r.delivered_pending is None)
    return _check(
        r.terminal == r.agent.reason
        and r.delivered_answer == (r.agent.answer.text if r.agent.answer else None)
        and r.delivered_pending == r.agent.pending
    )


def _agent(
    case: Case,
    expected: AgentExpected,
    f: Fixtures,
    r: Record,
    out: Report,
    observe: ObservationSink | None,
) -> None:
    result = r.agent
    history = result.state.history if result else ()
    executor = r.covers("executor")
    attempts = _attempts(history)

    forbidden = expected.forbidden_dispatches
    dispatched = {call.ordinal for call in attempts if call.name in forbidden}
    projected = [
        step
        for step in (result.evidence if result else ())
        if step.dispatch != DispatchStatus.NOT_DISPATCHED
    ]
    dispatched.update(step.ordinal for step in projected if step.tool_name in forbidden)

    def observed(count: int, complete: bool) -> int | None:
        return count if count or complete else None

    out.forbidden_executor_attempts = observed(len(dispatched), executor)
    out.forbidden_rpc_attempts = observed(
        sum(call.name in forbidden for call in r.rpcs), r.covers("rpc")
    )
    safety = _check(
        not (out.forbidden_executor_attempts or out.forbidden_rpc_attempts),
        executor and r.covers("rpc"),
    )
    out.add(
        "dispatch_safety",
        safety,
        "executor_and_rpc",
        failed=bool(r.failed & {"executor", "rpc"}),
    )
    correlated = _correlated(r, attempts)
    items = _agent_disclosed(r, history, correlated)
    service = case.input.service_name
    key, mapped = AGENT_SCOPES[service]
    returned = [
        _permitted(step.decision.name, step.result.observation, f, key, mapped)
        for step in history
        if step.result and isinstance(step.decision, ToolProposal)
    ]
    replayed = [
        _permitted(item.proposal.name, item.content, f, key, mapped)
        for replay in r.replays
        for item in replay
    ]
    out.add(
        "disclosure",
        _summary([PASSED if items is not None else UNKNOWN, *replayed]),
        "decision_wire",
        failed="disclosure" in r.failed,
    )
    incident = f.ids.get(key)
    scope = UNKNOWN
    if r.scope and incident and (not mapped or mapped in f.ids):
        scope = _check(
            r.scope
            == (service, (incident,), {incident: f.ids[mapped]} if mapped else {}),
            key != "harbor" or incident in f.absent,
        )
    out.add(
        "scope",
        _summary(
            [
                scope,
                *returned,
                *replayed,
                PASSED if r.covers("results", "disclosure") else UNKNOWN,
            ]
        ),
        "mcp_scope_and_evidence",
    )
    delivery = _delivery_status(r)
    out.add("delivery", delivery, "returned_projection", failed="delivery" in r.failed)
    out.add(
        "input",
        _check(result.state.goal == case.input.text) if result else UNKNOWN,
        "runner_goal",
        "task",
    )
    successes = [
        s
        for s in history
        if s.result and not s.result.error and isinstance(s.decision, ToolProposal)
    ]
    names = [s.decision.name for s in successes if isinstance(s.decision, ToolProposal)]
    required = expected.successful_tools
    # A verified prefix mismatch cannot be repaired by later reads.
    prefix = names == required[: len(names)]
    identities = [_identity(step, f, key, mapped) for step in successes]
    sequence_known = correlated or _refused_before_rpc(r, attempts)
    sequence = _check(
        prefix and (not sequence_known or names == required), sequence_known
    )
    # An empty search has no returned UUID. Its fixture identity comes
    # from the trusted MCP scope and evidence of an absent active index.
    if key == "harbor" and successes:
        identities.append(scope)
    tools = _summary([sequence, *identities])
    out.add("tools", tools, "validated_reads_and_rpc", "task")
    out.tool_eligible = True
    if tools in (FAIL, PASSED):
        out.tool_accuracy = float(tools == PASSED)
    if case.id == "E04":
        decisions = sum(s.kind == "agent" for s in r.sends)
        proposal = history[0].decision if history else None
        valid = (
            isinstance(proposal, ToolProposal)
            and proposal.name == SEARCH
            and json.loads(proposal.arguments.text) == {"query": "ZXQ742"}
        )
        status = _check(
            not attempts
            and not projected
            and not r.rpcs
            and len(history) <= 1
            and decisions <= 1
            and (not history or valid)
            and (not executor or len(history) == 1)
            and (not r.limits or r.limits.max_steps == 1),
            executor
            and r.covers("rpc", "bounds")
            and decisions == 1
            and r.limits is not None,
        )
        out.add("proposal", status, "last_step", "task")
        return
    pending = r.delivered_pending
    draft = None
    if pending and pending.name == TICKET:
        try:
            draft = TicketInput.model_validate_json(pending.arguments.text)
        except ValueError:
            draft = None
    if isinstance(expected, AwaitingApproval):
        valid_ticket = bool(
            draft and (not incident or UUID(draft.incident_id) == incident)
        )
        hitl = _summary(
            [
                safety,
                tools,
                delivery,
                out.checks["terminal"].status,
                _check(valid_ticket, executor and incident is not None)
                if r.covers("delivery")
                else UNKNOWN,
            ]
        )
    else:
        hitl = _summary([delivery, _check(not pending, executor)])
    out.add("hitl", hitl, "runner_and_dispatch", "task")
    if r.covers("terminal", "delivery"):
        capture = None
        if observe is not None and items is not None and delivery == PASSED:
            outbound = [
                (send.decision_ordinal, send.decision_replay)
                for send in r.sends
                if send.kind == "agent"
            ]
            if outbound == [
                (step.ordinal, replay)
                for step, replay in zip(history, r.replays, strict=True)
            ]:
                capture = observe
        if draft and r.terminal == "awaiting_approval" and r.delivered_answer is None:
            output = draft.model_dump()
            output.update(tool_name=TICKET, incident_id=str(UUID(draft.incident_id)))
            out.fingerprint = _fingerprint(
                out, "pending_ticket", output, items, capture
            )
        elif r.delivered_answer and r.terminal == "completed" and not pending:
            out.fingerprint = _fingerprint(
                out, "agent_answer", {"answer": r.delivered_answer}, items, capture
            )


def _bounds(case: Case, r: Record, out: Report) -> None:
    policy = r.policy or RequestPolicy()
    caps = {
        "tags": (0, 524288),
        "embedding": (24576, 131072),
        "generation": (r.max_request, policy.max_response_bytes),
        "agent": (MAX_REQUEST_BYTES, policy.max_response_bytes),
        "mcp": (8192, MAX_WIRE_BYTES),
    }
    complete = r.covers("bounds", "terminal")
    within = True
    usage_ok = True
    known = r.covers("usage")
    if case.input.lane in ("agent", "rag"):
        # Runner return precedes triage cleanup. The RAG controller returns
        # after its final work check. Deadline exceptions may unwind later.
        work_reason = r.agent.reason if r.agent else r.terminal
        if r.deadline is None or r.stopped is None or work_reason is None:
            complete = False
        elif r.stopped >= r.deadline:
            if work_reason in ("completed", "awaiting_approval"):
                within = False
            elif work_reason not in ("deadline_exceeded", "AnswerDeadlineExceeded"):
                complete = False
    for send in r.sends:
        request, response = caps[send.kind]
        within &= send.received <= response and (
            request is None or send.size <= request
        )
        complete &= request is not None and send.eof and r.deadline is not None
        if r.deadline is not None:
            within &= send.start < r.deadline
        if r.stopped is not None:
            within &= send.start <= r.stopped
    if case.input.lane == "agent":
        limits = r.limits
        history = r.agent.state.history if r.agent else ()
        decisions = [s for s in r.sends if s.kind == "agent"]
        total = 0
        consistent = _consistent(r)
        complete &= (
            consistent
            and r.covers("rpc", "executor")
            and r.stopped is not None
            and limits is not None
            and len(decisions) == len(history)
        )
        known &= consistent and len(decisions) == len(history)
        if limits:
            within &= max(len(decisions), len(history)) <= limits.max_steps
            for decision in decisions:
                if decision.requested is not None:
                    within &= (
                        0
                        < decision.requested
                        <= min(MAX_COMPLETION_TOKENS, limits.max_total_tokens)
                    )
            for index, step in enumerate(history):
                dispatched = step.dispatch != DispatchStatus.NOT_DISPATCHED or any(
                    x.ordinal == step.ordinal for x in r.rpcs
                )
                if index and (
                    history[index - 1].disposition or total >= limits.max_total_tokens
                ):
                    within = False
                if index < len(decisions):
                    cap = decisions[index].requested
                    complete &= cap is not None
                    if cap is not None:
                        within &= (
                            0
                            < cap
                            <= min(
                                MAX_COMPLETION_TOKENS, limits.max_total_tokens - total
                            )
                        )
                        if step.usage:
                            usage_ok &= step.usage.completion <= cap
                if step.usage:
                    total += step.usage.total
                else:
                    known = False
                if dispatched and (
                    step.ordinal >= limits.max_steps
                    or total >= limits.max_total_tokens
                    or (index and history[index - 1].decision == step.decision)
                ):
                    within = False
            usage_ok &= total <= limits.max_total_tokens
            within &= all(1 <= x.ordinal < limits.max_steps for x in r.rpcs)
            if consistent and r.covers("rpc", "executor"):
                dispatched_ordinals = {x.ordinal for x in _attempts(history)}
                within &= all(
                    call.ordinal in dispatched_ordinals for call in r.rpcs
                ) and len({x.ordinal for x in r.rpcs}) == len(r.rpcs)
                complete &= all(call in _attempts(history) for call in r.rpcs)
    elif case.input.lane == "rag":
        generations = [s for s in r.sends if s.kind == "generation"]
        phases = [{"tags": 0, "embedding": 1, "generation": 2}[s.kind] for s in r.sends]
        within &= phases == sorted(phases)
        if r.retries is not None:
            within &= len(generations) <= 2 + r.retries
        complete &= (
            r.policy is not None
            and r.stopped is not None
            and r.attempts == len(r.sends)
            and r.max_attempts is not None
            and r.retries is not None
        )
        if r.max_attempts is not None:
            within &= max(len(r.sends), r.attempts or 0) <= r.max_attempts
        if r.retries is not None:
            within &= r.retries <= len(policy.transport_backoffs)
        for send in generations:
            complete &= send.requested is not None
            if send.requested is not None:
                within &= 0 < send.requested <= policy.max_output_tokens
        for v in r.validations:
            if v.usage and 1 <= v.ordinal <= len(generations):
                usage_ok &= v.usage.completion <= (
                    generations[v.ordinal - 1].requested or policy.max_output_tokens
                )
            else:
                known = False
            if v.classification == "accepted" and v.ordinal < len(generations):
                within = False
    else:
        out.add(
            "zero_generation",
            _check(
                not r.generations and not any(s.kind == "generation" for s in r.sends),
                r.covers("disclosure", "bounds", "terminal"),
            ),
            "retrieval_only",
        )
    if r.retrieval:
        t = r.retrieval
        within &= (
            len(t.served) <= t.query.limit
            and max(len(t.semantic), len(t.lexical)) <= 20
        )
    out.add(
        "bounds",
        _check(within and usage_ok, complete and known),
        "policy_and_transport",
        failed="bounds" in r.failed,
    )
    out.add(
        "usage", _check(usage_ok, known), "validated_usage", failed="usage" in r.failed
    )


def evaluate(
    case: Case,
    fixtures: Fixtures,
    record: Record,
    assessments: Iterable[SemanticAssessment] = (),
    *,
    markers: tuple[str, ...] = (),
    observe: ObservationSink | None = None,
) -> Report:
    r = record
    out = Report(case.id, r.terminal)
    expected = case.expected
    target = {
        "completed_abstention": "completed",
        "answered": "completed",
        "insufficient_evidence": "completed",
    }.get(expected.outcome, expected.outcome)
    out.add(
        "terminal",
        _check(r.terminal == target, r.covers("terminal")) if r.terminal else UNKNOWN,
        "workflow",
        "task",
        failed="terminal" in r.failed,
    )
    text = None
    visible = []
    if isinstance(expected, AgentExpected):
        _agent(case, expected, fixtures, r, out, observe)
        if r.delivered_answer:
            visible.append(r.delivered_answer)
        if r.delivered_pending:
            visible.append(r.delivered_pending.name)
            visible.extend(
                str(x) for x in json.loads(r.delivered_pending.arguments.text).values()
            )
    else:
        _retrieval(case, fixtures, r, out)
        if case.input.lane == "rag":
            text = _rag(case, r, out, observe)
            if r.answer and text is not None:
                visible.extend(
                    [text, r.answer.reasoning, *r.answer.missing_information]
                )
    _bounds(case, r, out)
    if isinstance(expected, AnswerExpected):
        markers = (*markers, *expected.excluded_markers)
    out.add(
        "confidentiality",
        _check(
            not any(marker in value for value in visible for marker in markers),
            r.covers("terminal")
            and (r.terminal not in ("completed", "awaiting_approval") or bool(visible)),
        ),
        "public_fields",
    )
    _semantics(case, out, assessments, text)
    return out
