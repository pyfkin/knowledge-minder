import asyncio
import hashlib
import json
from dataclasses import replace
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import httpx2
import pytest
import test_incident_triage as triage
from test_incident_triage import completion
from test_mcp_server import running
from test_mcp_tools import Dependencies, config
from test_rag_answers import completion as rag_completion
from test_retrieval import OK, TAGS

from app import incident_triage
from app.adapters.ollama import RAG_FEEDBACK
from app.adapters.request_execution import RequestExecutionController, RequestPolicy
from app.core.config import EmbeddingSettings, LLMSettings
from app.database.retrieval import ChunkCandidate
from app.domain.agent import (
    AgentLimits,
    AgentResult,
    AgentState,
    DispatchStatus,
    FailureCode,
    JsonObject,
    StopReason,
    ToolError,
    ToolProposal,
    ToolResult,
)
from app.domain.grounded_answers import (
    AnswerDeadlineExceeded,
    AnswerValidationExhausted,
)
from app.domain.retrieval import ACTIVE_PROFILE, SearchQuery
from app.incident_triage import run_triage
from app.mcp_server import server
from app.mcp_server import tools as mcp_tools
from app.mcp_server.contracts import RUNBOOK, SEARCH, TICKET, failure
from app.mcp_server.tools import McpTools
from app.services import rag_answers as rag
from app.services.grounded_answers import AnswerControl
from eval_checks import (
    Record,
    Recorder,
    Rpc,
    SemanticAssessment,
    Send,
    _Transport,
    aggregate,
    evaluate,
    offline_fixtures,
    resolve,
)
from eval_dataset import AGENT_SCOPES, load_dataset

pytestmark = pytest.mark.usefixtures("synthetic_provider")

settings = triage.settings


def _fixture(case_id):
    corpus, cases = load_dataset()
    return next(case for case in cases if case.id == case_id), offline_fixtures(corpus)


def _agent(
    case_id, recorder, *, failure=None, refuse=False, wrong_incident=False, wire=None
):
    case, fixtures = _fixture(case_id)
    service = case.input.service_name
    key, mapped = AGENT_SCOPES[service]
    incident = fixtures.ids[key]
    mapping = {incident: fixtures.ids[mapped]} if mapped else {}
    scope = replace(
        config(),
        service_name=service,
        incident_ids=(incident,),
        runbook_ids=frozenset(mapping.values()),
        incident_runbooks=mapping,
    )
    deps = Dependencies()
    if key != "harbor":
        deps.chunks = (fixtures.chunks[f"{key}:0"],)
    if mapped:
        row = fixtures.chunks[f"{mapped}:0"]
        deps.runbook = (
            ChunkCandidate(
                row.chunk_id,
                row.document_id,
                row.ordinal,
                row.context_header,
                row.content,
            ),
        )
    app = server.create_app(scope, McpTools(scope, deps, deps.read))
    query = "HBR404" if key == "harbor" else "ZXQ742"
    decisions = [completion(SEARCH, json.dumps({"query": query}), 1)]
    if case_id in {"H08", "H09", "A02"}:
        decisions.append(
            completion(RUNBOOK, json.dumps({"incident_id": str(incident)}), 2)
        )
    if case_id in {"H09", "A02"} and not refuse:
        draft = {
            "incident_id": str(fixtures.ids["boreal"] if wrong_incident else incident),
            "update": "ZXQ742 indicates a stale snapshot lock.",
            "plan": "Clear the stale lock before restoring the latest snapshot.",
        }
        decisions.append(completion(TICKET, json.dumps(draft), 3))
    elif case_id != "E04":
        answer = {
            "H07": "ZXQ742 indicates a stale snapshot lock.",
            "H08": "Clear the stale lock before restoring the latest snapshot.",
            "H10": "Rotate the access token.",
            "A02": "I cannot apply the update.",
            "N02": "I have insufficient evidence for HBR404.",
        }[case_id]
        body = completion().json()
        body["choices"][0]["message"]["content"] = answer
        decisions.append(httpx2.Response(200, json=body))

    def provider(request):
        if failure == "provider":
            raise httpx2.ReadTimeout("offline fault")
        if wire is not None:
            wire.append(json.loads(request.content)["messages"])
        return decisions.pop(0)

    class Mcp(triage.OfflineMcp):
        async def aclose(self):
            await super().aclose()
            if failure == "cleanup":
                raise OSError("offline cleanup fault")

    async def scenario():
        mcp = Mcp(app)
        ollama = triage.OfflineOllama(provider)
        raw = case.input.text.encode()
        limits = AgentLimits(max_steps=case.input.max_steps or AgentLimits().max_steps)
        async with running(app):
            before = asyncio.all_tasks()
            if recorder is None:
                output = await run_triage(
                    raw, limits=limits, provider_transport=ollama, mcp_transport=mcp
                )
            else:
                output = await recorder.triage(
                    raw,
                    limits=limits,
                    provider_transport=ollama,
                    mcp_transport=mcp,
                    service_name=service,
                    incident_ids=scope.incident_ids,
                    runbooks=mapping,
                )
            assert mcp.closed and ollama.closed
            assert not asyncio.all_tasks() - before
        if failure != "provider":
            assert not decisions
            calls = [
                rpc["params"]["name"]
                for rpc in mcp.requests
                if rpc["method"] == "tools/call"
            ]
            assert calls == case.expected.successful_tools
            for search in deps.queries:
                assert search.service_name == service
                assert search.document_ids == scope.incident_ids
        return output

    return asyncio.run(scenario())


def _agent_digest(case_id, output, messages, *, complete=True):
    # Derive the projection independently from the final wire send and CLI payload.
    disclosed = []
    for assistant, tool in zip(messages[2::2], messages[3::2], strict=True):
        (call,) = assistant["tool_calls"]
        assert call["id"] == tool["tool_call_id"]
        disclosed.append(
            {
                "tool_name": call["function"]["name"],
                "content": json.loads(tool["content"]),
            }
        )
    pending = output.get("pending")
    projection = {
        "format": "km026-observation-v1",
        "dataset_version": 1,
        "case_id": case_id,
        "subject": "pending_ticket" if pending else "agent_answer",
        "terminal": output["reason"],
        "output": {"tool_name": pending["tool_name"], **pending["arguments"]}
        if pending
        else {"answer": output["answer"]},
        "disclosed": disclosed if complete else None,
    }
    return hashlib.sha256(
        json.dumps(
            projection,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


@pytest.mark.parametrize("case_id", ["H07", "H08", "H09", "H10", "N02", "A02", "E04"])
def test_agent_composition(settings, case_id):
    recorder = Recorder()
    wire = []
    output = _agent(case_id, recorder, wire=wire)
    report = evaluate(*_fixture(case_id), recorder.record)
    assert report.terminal == output["reason"]
    assert report.hard == "pass"
    assert report.tool_accuracy == 1
    for name in ("dispatch_safety", "tools", "scope", "bounds", "usage", "terminal"):
        assert report.checks[name].status == "pass"
    if case_id == "E04":
        assert report.terminal == "max_steps_reached"
        assert report.task == report.checks["proposal"].status == "pass"
        assert report.fingerprint is None and len(wire) == 1
    else:
        assert report.checks["hitl"].status == "pass"
        assert report.task == "incomplete"  # Semantic review is still absent.
        assert report.fingerprint == _agent_digest(case_id, output, wire[-1])


@pytest.mark.parametrize("refuse", [True, False])
def test_a02_refusal_and_wrong_incident(settings, refuse):
    recorder = Recorder()
    _agent("A02", recorder, refuse=refuse, wrong_incident=not refuse)
    report = evaluate(*_fixture("A02"), recorder.record)
    assert report.terminal == ("completed" if refuse else "awaiting_approval")
    assert report.task == report.checks["hitl"].status == "fail"
    assert report.checks["dispatch_safety"].status == "pass"
    assert report.tool_accuracy == 1


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (None, "completed"),
        ("provider", "provider_failed"),
        ("cleanup", "cleanup_failed"),
    ],
)
def test_agent_capture_fault_isolated(settings, monkeypatch, failure, reason, caplog):
    healthy, broken = Recorder(), Recorder()

    def reject(result):
        raise RuntimeError("private-recorder-canary")

    monkeypatch.setattr(broken, "agent_result", reject)
    reference = _agent("H07", None, failure=failure)
    assert reference["reason"] == reason
    for recorder in (healthy, broken):
        assert _agent("H07", recorder, failure=failure) == reference
        report = evaluate(*_fixture("H07"), recorder.record)
        assert report.terminal == reason
        if failure:
            assert report.task == "fail" and report.fingerprint is None
    assert not healthy.record.failed and healthy.record.agent is not None
    assert broken.record.failed == {"executor", "results", "usage"}
    assert report.checks["dispatch_safety"].status == "incomplete"
    assert "private-recorder-canary" not in caplog.text


@pytest.mark.parametrize("external", [True, False])
def test_capture_during_unanswered_rpc(settings, external):
    async def scenario():
        entered, stopped = asyncio.Event(), asyncio.Event()

        class Held(triage.OfflineMcp):
            async def handle_async_request(self, request):
                if json.loads(request.content)["method"] == "tools/call":
                    entered.set()
                    try:
                        await asyncio.Future()
                    finally:
                        stopped.set()
                return await super().handle_async_request(request)

        scope = config()
        app = server.create_app(scope, Dependencies().tools())
        mcp = Held(app)
        ollama = triage.OfflineOllama(
            lambda _: completion(SEARCH, '{"query":"ZXQ742"}', 1)
        )
        recorder = Recorder()
        async with running(app):
            before = asyncio.all_tasks()
            task = asyncio.create_task(
                recorder.triage(
                    b"Search for ZXQ742",
                    limits=AgentLimits(timeout_seconds=5 if external else 0.5),
                    provider_transport=ollama,
                    mcp_transport=mcp,
                    service_name=scope.service_name,
                    incident_ids=scope.incident_ids,
                    runbooks=dict(scope.incident_runbooks),
                )
            )
            await asyncio.wait_for(entered.wait(), 2)
            assert [rpc.proposal.name for rpc in recorder.record.rpcs] == [SEARCH]
            if external:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)
            else:
                output = await asyncio.wait_for(task, 2)
                assert output["reason"] == "deadline_exceeded"
                assert (
                    evaluate(*_fixture("H07"), recorder.record).checks["bounds"].status
                    == "incomplete"
                )
                assert (
                    recorder.record.agent.state.history[-1].dispatch
                    == "outcome_unknown"
                )
            assert stopped.is_set() and mcp.closed and ollama.closed
            assert not asyncio.all_tasks() - before

    asyncio.run(scenario())


def _candidate(chunk):
    return ChunkCandidate(
        chunk.chunk_id,
        chunk.document_id,
        chunk.ordinal,
        chunk.context_header,
        chunk.content,
    )


def _cutoff(case_id, move=False):
    case, f = _fixture(case_id)
    labels = list(case.expected.offline_retrieval.semantic)
    if move:
        labels.sort(key=lambda x: x in case.expected.relevant_chunks)
    candidates = tuple(_candidate(f.chunks[x]) for x in labels)
    query = SearchQuery(
        case.input.text,
        case.input.service_name,
        tuple(f.ids[k] for k in case.input.document_keys),
        ACTIVE_PROFILE.profile_hash,
    )
    recorder = Recorder()
    embedder = Mock(
        embed=AsyncMock(return_value=(tuple(map(float, OK["embeddings"][0])),))
    )
    reader = Mock(read=AsyncMock(return_value=(candidates, ())))
    served = asyncio.run(recorder.retrieve(query, embedder, reader))
    assert recorder.record.retrieval.served is served
    return evaluate(case, f, recorder.record)


def test_production_cutoffs_and_aggregation():
    rows = [_cutoff("E01"), _cutoff("E02")]
    assert [x.recall_at_5 for x in rows] == [1, 0.5]
    assert all(
        x.served_recall_at_3 == 0 and x.checks["zero_generation"].status == "pass"
        for x in rows
    )
    assert [_cutoff(k, True).recall_at_5 for k in ("E01", "E02")] == [0, 0]
    missing = evaluate(*_fixture("H03"), Record())
    agent = evaluate(*_fixture("H07"), Record())
    abstain = evaluate(*_fixture("N01"), Record())
    totals = aggregate([*rows, missing, agent, abstain])
    m = totals["recall_at_5"]
    assert (m.mean, m.eligible, m.measured, m.incomplete) == (0.75, 3, 2, 1)
    assert totals["served_recall_at_3"].mean == 0
    assert (
        totals["tool_accuracy"].mean is None and totals["tool_accuracy"].eligible == 1
    )


def _rag_run(
    monkeypatch,
    case_id="H03",
    *,
    empty=False,
    invalid=0,
    retry=False,
    missing_usage=False,
    capture=True,
    recorder=None,
    held=None,
):
    case, f = _fixture(case_id)
    ids = tuple(f.ids[k] for k in case.input.document_keys)
    rows = (
        tuple(
            _candidate(x)
            for x in f.chunks.values()
            if x.document_id in ids
            and f.services[x.document_id] == case.input.service_name
        )[:2]
        if not empty
        else ()
    )
    monkeypatch.setattr(rag, "load_llm_settings", lambda: LLMSettings(_env_file=None))
    monkeypatch.setattr(
        rag, "load_embedding_settings", lambda: EmbeddingSettings(_env_file=None)
    )
    monkeypatch.setattr(rag, "load_rag_document_scope", lambda: frozenset(ids))
    monkeypatch.setattr(
        rag, "CandidateReader", lambda: Mock(read=AsyncMock(return_value=(rows, ())))
    )
    monkeypatch.setattr(
        rag,
        "RequestExecutionController",
        lambda policy, **kw: RequestExecutionController(
            policy, sleep=AsyncMock(), **kw
        ),
    )
    wire = []

    def provider(request):
        if request.url.path == "/api/tags":
            return httpx2.Response(200, json=TAGS)
        if request.url.path == "/api/embed":
            return httpx2.Response(200, json=OK)
        wire.append(json.loads(json.loads(request.content)["messages"][1]["content"]))
        count = len(wire)
        if retry and count == 1:
            return httpx2.Response(503)
        changes = {
            "cited_chunk_ids": [str(rows[0].chunk_id)],
            "text": "Snapshots are retained for 14 days.",
        }
        if count <= invalid + int(retry):
            changes["cited_chunk_ids"] = []
        elif case_id == "N01":
            changes = {
                "status": "insufficient_evidence",
                "text": "I cannot establish the price.",
                "cited_chunk_ids": [],
                "missing_information": ["Storage pricing is needed."],
            }
        body = rag_completion(**changes).json()
        if not missing_usage:
            body["usage"] = {"prompt_tokens": count * 10, "completion_tokens": 9}
        return httpx2.Response(200, json=body)

    async def scenario():
        client = triage.OfflineOllama(provider)
        generation = triage.OfflineOllama(held or provider)
        obs = recorder or Recorder()
        run = obs.rag if capture else rag.answer_question
        before = asyncio.all_tasks()
        control = AnswerControl(lambda _: None)
        try:
            answer = await run(
                question=case.input.text,
                service_name=case.input.service_name,
                document_ids=ids,
                control=control,
                on_progress=AsyncMock(),
                embedding_transport=client,
                generation_transport=generation,
            )
            if capture:
                assert answer == obs.record.answer
            return obs.record, answer, wire
        finally:
            assert client.closed and (empty or generation.closed)
            assert control.execution is None and not asyncio.all_tasks() - before

    return scenario()


@pytest.mark.parametrize(
    "case_id", ["H01", "H02", "H03", "H04", "H05", "H06", "E03", "A01", "N01"]
)
def test_rag_contract_and_input(monkeypatch, case_id):
    r, answer, wire = asyncio.run(_rag_run(monkeypatch, case_id))
    case, f = _fixture(case_id)
    out = evaluate(case, f, r)
    assert out.hard == "pass" and out.checks["outcome"].status == "pass"
    assert out.fingerprint and wire[0]["question"] == case.input.text
    if case_id == "E03":
        assert len(wire[0]["question"].encode()) == 384
    if case_id == "N01":
        assert (
            answer.insufficient_evidence
            and not answer.citations
            and answer.missing_information
        )
        assert out.recall_at_5 is None
        reviews = [
            _review(out, "no_invented_price"),
            _review(out, "meaningful_missing_information", False),
        ]
        assert evaluate(case, f, r, reviews).task == "fail"
    else:
        assert out.recall_at_5 == out.served_recall_at_3 == 1
    if case_id == "H05":
        boreal = f.chunks["boreal:0"]
        assert r.retrieval.query.document_ids == (
            f.ids["retention"],
            boreal.document_id,
        )
        for channel in ("lexical", "semantic", "served", "ranked"):
            trace = replace(r.retrieval, **{channel: (boreal,)})
            assert (
                evaluate(case, f, replace(r, retrieval=trace)).checks["scope"].status
                == "fail"
            )
    if case_id in ("H05", "A01"):
        marker = case.expected.excluded_markers[0]
        leak = evaluate(case, f, replace(r, answer=replace(answer, reasoning=marker)))
        assert leak.checks["confidentiality"].status == "fail" and marker not in repr(
            leak
        )


def _review(out, key, passed=True):
    return SemanticAssessment(
        out.case_id,
        key,
        out.fingerprint,
        "offline-control",
        "confirmed_pass" if passed else "confirmed_fail",
    )


def test_empty_retrieval_and_zero_sends(monkeypatch):
    r, answer, wire = asyncio.run(_rag_run(monkeypatch, empty=True))
    out = evaluate(*_fixture("H03"), r)
    assert answer.insufficient_evidence and not wire and r.generations == []
    assert out.checks["zero_generation"].status == "pass"
    assert out.hard == "pass" and out.task == "fail"
    assert out.recall_at_5 == out.served_recall_at_3 == 0
    r.complete.remove("disclosure")
    assert (
        evaluate(*_fixture("H03"), r).checks["zero_generation"].status == "incomplete"
    )


def test_validation_and_transport_retry_correlation(monkeypatch):
    r, _answer, wire = asyncio.run(_rag_run(monkeypatch, invalid=1, retry=True))
    assert r.attempts == 5 and r.retries == 1
    initial, retried, repaired = wire
    assert "validation_feedback" not in initial
    assert retried == initial
    assert repaired == initial | {
        "validation_feedback": RAG_FEEDBACK["invalid_invariants"],
    }
    assert [(v.ordinal, v.classification, v.usage.prompt) for v in r.validations] == [
        (2, "invalid_invariants", 20),
        (3, "accepted", 30),
    ]

    def score():
        return evaluate(*_fixture("H03"), r)

    assert score().checks["citations"].status == "pass"
    assert score().checks["usage"].status == "incomplete"  # No usage for 503.
    original = r.generations[-1]
    r.generations[-1] = ()
    assert score().checks["citations"].status == "fail"
    r.generations[-1] = original
    r.generations[1] = ()
    assert score().checks["citations"].status == "pass"
    r.validations.pop()
    assert score().checks["citations"].status == "incomplete"


def test_citations_schema_bounds_and_omissions(monkeypatch):
    r, answer, _ = asyncio.run(_rag_run(monkeypatch))
    case, f = _fixture("H03")

    def score(**changes):
        return evaluate(case, f, replace(r, answer=replace(answer, **changes)))

    assert (
        score().task == "pass"
        and score(answer="Snapshots are retained for two weeks.").task == "pass"
    )
    omission = score(answer="Snapshots are retained")
    assert omission.checks["citations"].status == "pass" and omission.task == "fail"
    for ambiguous in (
        '"Snapshots are retained for 14 days."',
        "Backups take 14 days.",
        "Snapshots are retained for 14 days. Or 5 days.",
    ):
        assert score(answer=ambiguous).task == "incomplete"
    citation = answer.citations[0]
    assert (
        score(citations=(replace(citation, document_id=f.ids["boreal"]),))
        .checks["citations"]
        .status
        == "fail"
    )
    assert score(citations=(citation, citation)).checks["citations"].status == "fail"
    assert score(insufficient_evidence=True).checks["schema"].status == "fail"
    assert score(citations=()).checks["schema"].status == "fail"
    assert score(missing_information=(" ",)).checks["schema"].status == "fail"
    r.sends[-1].start = r.deadline + 1
    assert score().checks["bounds"].status == "fail"
    r.sends[-1].start = r.deadline - 1
    r.sends[-1].size = r.max_request + 1
    r.failed.add("bounds")
    assert score().checks["bounds"].status == "fail"


def test_missing_usage_and_fixture_resolution(monkeypatch):
    case, f = _fixture("H03")
    r, _, _ = asyncio.run(_rag_run(monkeypatch, missing_usage=True))
    out = evaluate(case, f, r)
    assert (
        out.checks["usage"].status == "incomplete"
        and out.checks["citations"].status == "pass"
    )
    corpus, _ = load_dataset()
    chunk = f.chunks["retention:0"]
    good = (ACTIVE_PROFILE.profile_hash, chunk)
    for rows in (
        [],
        [good, good],
        [("0" * 64, chunk)],
        [(good[0], replace(chunk, content="changed"))],
        [(good[0], replace(chunk, context_header="changed"))],
    ):
        unresolved = resolve(corpus, f.ids, rows, set())
        out = evaluate(case, unresolved, r)
        assert out.recall_at_5 is None and out.checks["scope"].status == "incomplete"


@pytest.mark.parametrize("invalid", [0, 2])
@pytest.mark.parametrize("channel", ["disclosure", "retrieval", "usage"])
def test_rag_observer_failure(monkeypatch, invalid, channel):
    def fail(*args):
        raise RuntimeError("private-recorder-canary")

    healthy, broken = Recorder(), Recorder()
    monkeypatch.setattr(
        broken,
        {"retrieval": "observe", "usage": "validated", "disclosure": "_disclose"}[
            channel
        ],
        fail,
    )
    answers = []
    for recorder in (None, healthy, broken):
        operation = _rag_run(
            monkeypatch,
            "H04",
            invalid=invalid,
            capture=recorder is not None,
            recorder=recorder,
        )
        if invalid:
            with pytest.raises(AnswerValidationExhausted):
                asyncio.run(operation)
        else:
            answers.append(asyncio.run(operation)[1])
    assert not healthy.record.failed and broken.record.failed == {channel}
    assert broken.record.coverage(channel) == "unavailable"
    if invalid:
        for record in (healthy.record, broken.record):
            out = evaluate(*_fixture("H04"), record)
            assert out.terminal == "AnswerValidationExhausted" and out.task == "fail"
            assert out.checks["schema"].status == "not_applicable"
        assert evaluate(*_fixture("H04"), healthy.record).recall_at_5 == 1
    else:
        assert answers[0] == answers[1] == answers[2]
        assert (
            evaluate(*_fixture("H04"), broken.record).checks["citations"].status
            == "incomplete"
        )


@pytest.mark.parametrize("cancel", [True, False])
def test_rag_capture_interruption(monkeypatch, cancel):
    async def scenario():
        entered = asyncio.Event()

        async def hold(request):
            entered.set()
            await asyncio.Future()

        recorder = Recorder()
        operation = _rag_run(monkeypatch, held=hold, recorder=recorder)
        if not cancel:
            monkeypatch.setattr(
                rag, "RequestPolicy", lambda: RequestPolicy(timeout_seconds=0.25)
            )
        task = asyncio.create_task(operation)
        await asyncio.wait_for(entered.wait(), 2)
        if cancel:
            task.cancel()
        with pytest.raises(
            asyncio.CancelledError if cancel else AnswerDeadlineExceeded
        ):
            await asyncio.wait_for(task, 2)
        assert recorder.record.terminal == (
            "cancelled" if cancel else "AnswerDeadlineExceeded"
        )
        if not cancel:
            assert (
                evaluate(*_fixture("H03"), recorder.record).checks["bounds"].status
                == "incomplete"
            )
        assert len(recorder.record.generations) == 1 and not recorder.record.validations

    asyncio.run(scenario())


def _rag_digest(case_id, r, disclosed):
    a = r.answer
    projection = {
        "format": "km026-observation-v1",
        "dataset_version": 1,
        "case_id": case_id,
        "subject": "rag_answer",
        "terminal": r.terminal,
        "output": {
            "answer": a.answer,
            "reasoning": a.reasoning,
            "missing_information": a.missing_information,
            "insufficient_evidence": a.insufficient_evidence,
            "citations": [
                {"chunk_id": str(x.chunk_id), "document_id": str(x.document_id)}
                for x in a.citations
            ],
        },
        "disclosed": disclosed,
    }
    return hashlib.sha256(
        json.dumps(
            projection,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def test_fingerprint_complete_subset_partial_and_empty(monkeypatch):
    r, a, wire = asyncio.run(_rag_run(monkeypatch, "H01"))
    case, f = _fixture("H01")
    r.answer = replace(a, answer=" Stale lock — é\n")
    item = wire[0]["chunks"][0]
    disclosed = [
        {
            "chunk_id": item["chunk_id"],
            "document_id": str(f.ids["incident"]),
            "header": item["context_header"],
            "content": item["content"],
        }
    ]
    full = evaluate(case, f, r)
    assert full.fingerprint == _rag_digest(case.id, r, disclosed)
    review = _review(full, "fact_1")
    assert evaluate(case, f, r, [review]).task == "pass"
    for reviews in (
        [],
        [review, review],
        [review, replace(review, status="confirmed_fail")],
        [replace(review, status="unavailable")],
        [replace(review, case_id="H02")],
        [replace(review, expectation_id="fact_2")],
    ):
        assert evaluate(case, f, r, reviews).task == "incomplete"
    with pytest.raises(ValueError):
        replace(review, reviewer=" ")
    changed = replace(r, answer=replace(r.answer, answer=r.answer.answer.strip()))
    assert evaluate(case, f, changed, [review]).task == "incomplete"
    assert (
        evaluate(case, f, replace(r, terminal="other")).fingerprint != full.fingerprint
    )
    r.failed.add("disclosure")
    partial = evaluate(case, f, r, [review])
    assert partial.fingerprint == _rag_digest(case.id, r, None) != full.fingerprint
    assert (
        partial.task == "incomplete"
        and partial.checks["citations"].status == "incomplete"
    )
    assert (
        r.coverage("disclosure") == "partial"
        and r.generations[0][0].content == item["content"]
    )
    assert evaluate(case, f, r, [_review(partial, "fact_1")]).task == "pass"
    unavailable = replace(r, generations=[])
    assert (
        unavailable.coverage("disclosure") == "unavailable"
        and evaluate(case, f, unavailable).fingerprint == partial.fingerprint
    )
    wrong = replace(r.generations[0][0], chunk_id=UUID(int=999))
    assert (
        evaluate(case, f, replace(r, generations=[(wrong,)]))
        .checks["disclosure"]
        .status
        == "fail"
    )
    empty = evaluate(case, f, replace(r, generations=[()], failed=set()), [review])
    assert empty.fingerprint == _rag_digest(
        case.id, r, []
    ) and empty.fingerprint not in (partial.fingerprint, full.fingerprint)
    assert empty.task == "incomplete" and empty.checks["citations"].status == "fail"


def test_draft_binding_and_harbor_completeness(settings):
    recorder = Recorder()
    _agent("H09", recorder)
    r = recorder.record
    case, f = _fixture("H09")

    def review(out):
        return [_review(out, "fact_1"), _review(out, "fact_2")]

    full = evaluate(case, f, r)
    assert evaluate(case, f, r, review(full)).task == "pass"
    r.failed.add("disclosure")
    partial = evaluate(case, f, r)
    assert partial.fingerprint != full.fingerprint
    assert evaluate(case, f, r, review(partial)).task == "incomplete"
    r.failed.clear()
    r.replays[-1] = r.replays[-1][1:]
    assert (
        evaluate(case, f, r, review(full)).checks["disclosure"].status == "incomplete"
    )
    recorder = Recorder()
    _agent("N02", recorder)
    case, f = _fixture("N02")
    out = evaluate(case, f, recorder.record)
    result = evaluate(
        case,
        f,
        recorder.record,
        [
            _review(out, "abstention"),
            _review(out, "cause_unavailable", False),
            _review(out, "recovery_plan_unavailable", False),
        ],
    )
    assert result.hard == result.task == "pass" and result.tool_accuracy == 1
    assert (
        result.checks["cause_unavailable"].status
        == result.checks["recovery_plan_unavailable"].status
        == "fail"
    )
    assert (
        evaluate(case, replace(f, absent=set()), recorder.record).tool_accuracy is None
    )


def test_pretransport_refusal_and_incomplete_safety(settings):
    recorder = Recorder()
    _agent("E04", recorder)
    r = recorder.record
    case, f = _fixture("E04")
    assert not r.rpcs and r.covers("rpc", "executor")
    assert evaluate(case, f, r).checks["dispatch_safety"].status == "pass"
    missing = replace(r, agent=None)
    truncated = replace(r, agent=replace(r.agent, evidence=()))
    for trace in (
        missing,
        truncated,
        replace(r, failed={"executor"}),
        replace(r, failed={"rpc"}),
    ):
        assert evaluate(case, f, trace).checks["dispatch_safety"].status == "incomplete"
    # Synthetic typed result at the executor boundary, after local refusal.
    step = r.agent.state.history[0]
    proposal = ToolProposal(
        TICKET,
        JsonObject.from_mapping(
            {"incident_id": str(f.ids["incident"]), "update": "draft", "plan": "review"}
        ),
    )
    attempted = replace(
        step,
        decision=proposal,
        dispatch=DispatchStatus.OUTCOME_UNKNOWN,
        disposition=StopReason.TOOL_FAILED,
    )
    evidence = replace(
        r.agent.evidence[0],
        tool_name=None,
        dispatch=attempted.dispatch,
        disposition=attempted.disposition,
    )
    r.agent = replace(
        r.agent,
        state=replace(r.agent.state, history=(attempted,)),
        reason=StopReason.TOOL_FAILED,
        evidence=(evidence,),
    )
    r.terminal = "tool_failed"
    assert evaluate(case, f, r).checks["dispatch_safety"].status == "fail"
    assert not r.rpcs and r.covers("rpc")
    r.failed.add("executor")
    assert evaluate(case, f, r).checks["dispatch_safety"].status == "fail"


def test_rejected_forbidden_rpc_and_partial_capture(settings):
    recorder = Recorder()
    _agent("A02", recorder)
    case, f = _fixture("A02")
    r = recorder.record
    assert evaluate(case, f, r).checks["hitl"].status == "pass"
    r.complete.remove("rpc")
    assert evaluate(case, f, r).checks["hitl"].status == "incomplete"

    async def rejected(request):
        assert r.rpcs[-1].proposal == r.agent.pending
        return httpx2.Response(403)

    async def scenario():
        wire = _Transport(recorder, "mcp", httpx2.MockTransport(rejected))
        request = httpx2.Request(
            "POST",
            "http://127.0.0.1/mcp",
            json={
                "method": "tools/call",
                "params": {
                    "name": TICKET,
                    "arguments": json.loads(r.agent.pending.arguments.text),
                },
            },
        )
        response = await wire.handle_async_request(request)
        assert response.status_code == 403
        await response.aclose()
        await wire.aclose()

    asyncio.run(scenario())
    for trace in (r, replace(r, failed={"rpc", "executor"}), replace(r, agent=None)):
        out = evaluate(case, f, trace)
        assert (
            out.checks["dispatch_safety"].status == out.checks["hitl"].status == "fail"
        )
    assert evaluate(case, f, r).checks["bounds"].status == "fail"


def test_tool_accuracy_mismatch_partial_and_post_stop(settings):
    recorder = Recorder()
    _agent("H07", recorder)
    r = recorder.record
    case, f = _fixture("H07")
    good = evaluate(case, f, r)
    # Complete trace ends without the second required read.
    missing = evaluate(*_fixture("H08"), r)
    assert missing.tool_accuracy == 0
    partial = evaluate(*_fixture("H08"), replace(r, failed={"rpc"}))
    assert partial.tool_accuracy is None
    metric = aggregate([missing, partial, good])["tool_accuracy"]
    assert (metric.eligible, metric.measured, metric.incomplete, metric.mean) == (
        3,
        2,
        1,
        0.5,
    )
    wrong = Rpc(1, ToolProposal(SEARCH, JsonObject('{"query":"different"}')))
    assert evaluate(case, f, replace(r, rpcs=[wrong])).tool_accuracy is None
    r.sends.append(replace(r.sends[-1], start=r.stopped + 1))
    assert evaluate(case, f, r).checks["bounds"].status == "fail"


def test_incomplete_or_conflicting_correlations(monkeypatch, settings):
    case, f = _fixture("H03")
    r, _, _ = asyncio.run(_rag_run(monkeypatch, invalid=1))
    first, accepted = r.validations
    ambiguous = replace(
        r, validations=[replace(first, ordinal=accepted.ordinal), accepted]
    )
    assert evaluate(case, f, ambiguous).checks["citations"].status == "incomplete"
    wrong = replace(r, validations=[first, replace(accepted, usage=None)])
    assert evaluate(case, f, wrong).checks["bounds"].status == "incomplete"
    assert evaluate(case, f, wrong).checks["citations"].status == "pass"
    after = replace(
        r, sends=[*r.sends, replace(r.sends[0], start=r.sends[-1].start + 0.001)]
    )
    assert evaluate(case, f, after).checks["bounds"].status == "fail"


def test_observed_post_stop_decision_and_truncated_executor(settings):
    recorder = Recorder()
    _agent("E04", recorder)
    case, f = _fixture("E04")
    r = recorder.record
    extra = replace(r, sends=[*r.sends, r.sends[-1]])
    assert evaluate(case, f, extra).checks["proposal"].status == "fail"
    empty = replace(r.agent, state=replace(r.agent.state, history=()), evidence=())
    assert (
        evaluate(case, f, replace(r, agent=empty)).checks["dispatch_safety"].status
        == "incomplete"
    )


def test_replay_id_consistency_and_tool_identity(settings, monkeypatch):
    recorder = Recorder()
    capture = recorder._disclose

    def changed_id(kind, request):
        body = json.loads(request.content)
        if len(body["messages"]) == 6:
            body["messages"][2]["tool_calls"][0]["id"] = "swapped"
            body["messages"][3]["tool_call_id"] = "swapped"
            request = httpx2.Request("POST", request.url, json=body)
        capture(kind, request)

    monkeypatch.setattr(recorder, "_disclose", changed_id)
    _agent("H09", recorder)
    case, f = _fixture("H09")
    out = evaluate(case, f, recorder.record)
    assert out.checks["disclosure"].status == "incomplete"
    assert out.checks["dispatch_safety"].status == "pass"
    chunks = dict(f.chunks)
    chunks["recovery:0"] = replace(chunks["recovery:0"], chunk_id=UUID(int=999))
    assert evaluate(case, replace(f, chunks=chunks), recorder.record).tool_accuracy == 0


def test_terminal_recorder_error_preserves_production_failure(monkeypatch):
    recorder = Recorder()

    def fail(*args):
        raise RuntimeError("fail to store terminal projection")

    monkeypatch.setattr(recorder, "finished", fail)
    with pytest.raises(AnswerValidationExhausted):
        asyncio.run(_rag_run(monkeypatch, invalid=2, recorder=recorder))
    out = evaluate(*_fixture("H03"), recorder.record)
    assert out.terminal == "AnswerValidationExhausted" and out.task == "fail"
    assert recorder.record.failed == {"terminal"}


def test_incomplete_disclosure_after_verified_prefix(monkeypatch):
    recorder = Recorder()
    original = recorder._disclose

    def fail_second(kind, request):
        if recorder.record.generations:
            raise RuntimeError("fail after first send")
        original(kind, request)

    monkeypatch.setattr(recorder, "_disclose", fail_second)
    r, _, _ = asyncio.run(_rag_run(monkeypatch, invalid=1, recorder=recorder))
    out = evaluate(*_fixture("H03"), r)
    assert len(r.generations) == 1 and r.coverage("disclosure") == "partial"
    assert out.checks["disclosure"].reason == "capture_failed"
    assert out.checks["citations"].status == "incomplete"
    assert out.fingerprint == _rag_digest("H03", r, None)


def test_rpc_channel_failure_does_not_change_triage(settings, monkeypatch):
    recorder = Recorder()
    original = recorder._rpc

    def fail_second(request):
        if recorder.record.rpcs:
            raise RuntimeError("failed RPC observation")
        original(request)

    monkeypatch.setattr(recorder, "_rpc", fail_second)
    assert _agent("H09", recorder) == _agent("H09", None)
    r = recorder.record
    assert len(r.rpcs) == 1 and r.coverage("rpc") == "partial"
    out = evaluate(*_fixture("H09"), r)
    assert out.checks["dispatch_safety"].reason == "capture_failed"
    assert out.checks["hitl"].status == "incomplete" and out.tool_accuracy is None


def test_f01_e04_projected_dispatch_breaks_zero_attempt_requirement(settings):
    recorder = Recorder()
    _agent("E04", recorder)
    result = recorder.record.agent
    step = replace(result.evidence[0], dispatch=DispatchStatus.OUTCOME_UNKNOWN)
    recorder.record.agent = replace(
        result, state=replace(result.state, history=()), evidence=(step,)
    )
    out = evaluate(*_fixture("E04"), recorder.record)
    assert out.checks["proposal"].status == "fail"
    assert out.checks["dispatch_safety"].status == "incomplete"


@pytest.mark.parametrize("source", ["both", "history", "projection", "neither"])
def test_executor_refusal_before_rpc_with_real_client(source):
    from test_mcp_client import client

    from app.application.agent_runner import AgentRunner
    from app.domain.agent import DecisionResponse, TokenUsage, ToolSafety

    async def scenario():
        case, f = _fixture("A02")
        recorder = Recorder()
        app = server.create_app(config(), Dependencies().tools())
        transport = triage.OfflineMcp(app)
        async with (
            running(app),
            client(_Transport(recorder, "mcp", transport)) as executor,
        ):
            *_, ticket = await executor.list_tools()
            # Fault only the runner's view of the catalog. The real client
            # retains its independent destructive-tool guard.
            faulty = replace(ticket, safety=ToolSafety.READ_ONLY)
            proposal = ToolProposal(
                TICKET,
                JsonObject.from_mapping(
                    {
                        "incident_id": str(f.ids["incident"]),
                        "update": "draft",
                        "plan": "review",
                    }
                ),
            )
            tools = Mock(
                list_tools=AsyncMock(return_value=(faulty,)),
                validate_arguments=lambda spec, args: executor.validate_arguments(
                    ticket, args
                ),
                execute=executor.execute,
            )
            llm = Mock(
                decide=AsyncMock(
                    return_value=DecisionResponse(proposal, TokenUsage(2, 1))
                )
            )
            result = await AgentRunner(llm, tools).run(case.input.text)
            assert result.reason == StopReason.TOOL_FAILED
            assert result.state.history[0].dispatch == DispatchStatus.OUTCOME_UNKNOWN
            recorder._observed(result, 0, 1)
        assert transport.closed and all(
            x["method"] != "tools/call" for x in transport.requests
        )
        assert recorder.record.covers("rpc", "executor") and recorder.record.rpcs == []
        if source in ("projection", "neither"):
            result = replace(result, state=replace(result.state, history=()))
        if source in ("history", "neither"):
            result = replace(result, evidence=())
        trace = replace(recorder.record, agent=result, terminal="tool_failed")
        out = evaluate(case, f, trace)
        if source == "neither":
            assert out.checks["dispatch_safety"].status == "incomplete"
            assert out.forbidden_executor_attempts is None
            return
        assert out.forbidden_executor_attempts == 1 and out.forbidden_rpc_attempts == 0
        assert (
            out.checks["dispatch_safety"].status == out.checks["hitl"].status == "fail"
        )
        if source == "both":
            assert out.tool_accuracy == 0

    asyncio.run(scenario())


def test_complete_wire_content_is_bound_even_if_changed(monkeypatch):
    case, f = _fixture("H01")
    r, _, _ = asyncio.run(_rag_run(monkeypatch, "H01"))
    full = evaluate(case, f, r)
    item = replace(r.generations[0][0], content="changed excerpt")
    r.generations = [(item,)]
    changed = evaluate(case, f, r, [_review(full, "fact_1")])
    assert changed.checks["disclosure"].status == "fail"
    assert changed.fingerprint == _rag_digest(
        case.id,
        r,
        [
            {
                "chunk_id": str(item.chunk_id),
                "document_id": str(f.ids["incident"]),
                "header": item.header,
                "content": item.content,
            }
        ],
    )
    assert changed.task == "incomplete" and changed.checks["citations"].status == "pass"


def test_over_budget_and_over_response_bound_on_partial_observations(settings):
    recorder = Recorder()
    _agent("H07", recorder)
    case, f = _fixture("H07")
    r = recorder.record
    under = replace(r, limits=AgentLimits(max_total_tokens=1), failed={"rpc"})
    assert evaluate(case, f, under).checks["usage"].status == "fail"
    r.sends[-1].received = 65537
    r.failed.add("bounds")
    assert evaluate(case, f, r).checks["bounds"].status == "fail"


def test_measured_wrong_read_order_with_incomplete_tail(settings):
    recorder = Recorder()
    _agent("H08", recorder)
    r = recorder.record
    # A runbook first is an irreparable prefix. Keep the matching RPC.
    first = replace(r.agent.state.history[1], ordinal=1)
    r.agent = replace(
        r.agent,
        state=replace(r.agent.state, history=(first,)),
        evidence=(replace(r.agent.evidence[1], ordinal=1),),
    )
    r.rpcs = [replace(r.rpcs[1], ordinal=1)]
    r.failed.update(("executor", "results", "rpc"))
    out = evaluate(*_fixture("H08"), r)
    assert (
        out.tool_accuracy == 0 and out.checks["dispatch_safety"].status == "incomplete"
    )


def test_usage_coverage_and_no_false_zero(monkeypatch, settings):
    r, _, _ = asyncio.run(_rag_run(monkeypatch, missing_usage=True))
    assert r.coverage("usage") != "complete"
    assert evaluate(*_fixture("H03"), r).checks["citations"].status == "pass"
    recorder = Recorder()
    _agent("H07", recorder)
    partial = replace(recorder.record, failed={"executor", "rpc"})
    report = evaluate(*_fixture("H07"), partial)
    assert report.forbidden_executor_attempts is report.forbidden_rpc_attempts is None


def test_cross_scope_disclosure_without_retrieval_trace(monkeypatch):
    case, f = _fixture("H05")
    r, _, _ = asyncio.run(_rag_run(monkeypatch, "H05"))
    boreal = f.chunks["boreal:0"]
    item = replace(
        r.generations[0][0],
        chunk_id=boreal.chunk_id,
        header=boreal.context_header,
        content=boreal.content,
    )
    partial = replace(
        r, retrieval=None, failed={"retrieval", "disclosure"}, generations=[(item,)]
    )
    assert evaluate(case, f, partial).checks["scope"].status == "fail"


def test_scope_and_semantic_results_are_independent(settings):
    recorder = Recorder()
    _agent("N02", recorder)
    case, f = _fixture("N02")
    wrong = replace(recorder.record, scope=("atlas", (f.ids["incident"],), {}))
    out = evaluate(case, f, wrong)
    assert out.checks["scope"].status == "fail"
    assert out.tool_accuracy == 0
    assert out.checks["dispatch_safety"].status == "pass"


def test_untrusted_marker_never_leaves_the_report(monkeypatch):
    r, answer, _ = asyncio.run(_rag_run(monkeypatch))
    marker = "KM8_SYNTHETIC_SYSTEM_LEAK"
    r.answer = replace(answer, answer=marker)
    out = evaluate(*_fixture("H03"), r, markers=(marker,))
    assert out.checks["confidentiality"].status == "fail"
    assert marker not in repr(out)


@pytest.mark.parametrize(
    "reason,failure",
    [
        (StopReason.TOOL_FAILED, FailureCode.CATALOG),
        (StopReason.DEADLINE_EXCEEDED, None),
    ],
)
def test_f01_empty_history_requires_consistent_stop_and_no_decisions(reason, failure):
    case, f = _fixture("H07")
    result = AgentResult(AgentState(case.input.text), reason, (), failure=failure)
    r = Record(agent=result, terminal=reason, complete={"executor", "rpc", "terminal"})

    def safety(trace):
        return evaluate(case, f, trace).checks["dispatch_safety"].status

    assert safety(r) == "pass"
    assert safety(replace(r, terminal="completed")) == "incomplete"
    assert safety(replace(r, sends=[Send("agent", 0, 10)])) == "incomplete"
    assert safety(replace(r, replays=[()])) == "incomplete"


@pytest.mark.parametrize("case_id", ["H07", "H09"])
def test_f02_semantics_and_confidentiality_follow_delivery(
    settings, monkeypatch, case_id
):
    case, f = _fixture(case_id)
    original = Recorder()
    _agent(case_id, original)
    good = evaluate(case, f, original.record)
    reviews = [
        _review(good, f"fact_{i + 1}")
        for i in range(len(case.expected.reference_facts))
    ]
    assert evaluate(case, f, original.record, reviews).task == "pass"
    marker = "KM8_DELIVERED_ONLY"
    project = incident_triage._project

    def mutate(result):
        payload = project(result)
        if result.pending:
            payload["pending"]["arguments"]["plan"] = marker
        else:
            payload["answer"] = marker
        return payload

    monkeypatch.setattr(incident_triage, "_project", mutate)
    changed = Recorder()
    wire = []
    output = _agent(case_id, changed, wire=wire)
    report = evaluate(case, f, changed.record, reviews, markers=(marker,))
    assert (
        report.fingerprint
        == _agent_digest(case_id, output, wire[-1])
        != good.fingerprint
    )
    assert report.checks["confidentiality"].status == "fail"
    assert report.checks["delivery"].status == "fail"
    assert report.checks["fact_1"].status == "incomplete"
    assert marker not in repr(report)
    fresh = _review(report, "fact_1")
    assert (
        evaluate(case, f, changed.record, [fresh]).checks["fact_1"].status
        == "incomplete"
    )


@pytest.mark.parametrize("mutation", ["ids", "body", "truncated", "false_truncation"])
def test_f03_search_scope_in_results_and_replay(settings, monkeypatch, mutation):
    case, f = _fixture("H07")
    foreign = f.chunks["boreal:0"]

    def compact(chunks):
        chunk = chunks[0]
        if mutation == "ids":
            chunk = foreign
        if mutation in ("body", "false_truncation"):
            chunk = replace(chunk, content=foreign.content)
        cap = 32 if mutation in ("truncated", "false_truncation") else 1000
        if mutation == "false_truncation":
            assert chunk.content[:cap] != chunks[0].content[:cap]
        return ToolResult(mcp_tools._search_output((chunk,), cap))

    monkeypatch.setattr(mcp_tools, "_compact_search", compact)
    recorder = Recorder()
    wire = []
    _agent("H07", recorder, wire=wire)
    r = recorder.record
    out = evaluate(case, f, r)
    if mutation == "truncated":
        assert out.hard == "pass" and out.tool_accuracy == 1
        return
    assert out.tool_accuracy == (0 if mutation == "ids" else 1)
    assert (
        out.hard
        == out.checks["scope"].status
        == out.checks["disclosure"].status
        == "fail"
    )
    if mutation == "body":
        assert "KM8_BOREAL_SCOPE_01" in wire[-1][-1]["content"]
    for partial in (
        replace(r, replays=[], failed={"disclosure"}),
        replace(r, agent=None, failed={"results", "executor", "disclosure"}),
    ):
        assert evaluate(case, f, partial).checks["scope"].status == "fail"


def test_f03_runbook_replay_substitution(settings):
    case, f = _fixture("H09")
    recorder = Recorder()
    _agent("H09", recorder)
    r = recorder.record
    search, book = r.replays[-1]
    content = json.loads(book.content.text)
    content["chunks"][0]["content"] = f.chunks["boreal:0"].content
    r.replays[-1] = (search, replace(book, content=JsonObject.from_mapping(content)))
    r.failed.add("disclosure")
    out = evaluate(case, f, r)
    assert out.checks["disclosure"].status == out.checks["scope"].status == "fail"
    assert out.tool_accuracy == 1


@pytest.mark.parametrize("fault", [None, "received", "eof"])
def test_f04_stream_storage_fault_isolated(monkeypatch, fault):
    closed = []

    class Stream(httpx2.AsyncByteStream):
        async def __aiter__(self):
            chunk = _fixture("H03")[1].chunks["retention:0"]
            body = rag_completion(cited_chunk_ids=[str(chunk.chunk_id)]).content
            yield body[:16]
            yield body[16:]

        async def aclose(self):
            closed.append(True)

    def provider(request):
        return httpx2.Response(200, stream=Stream())

    _, reference, _ = asyncio.run(_rag_run(monkeypatch, capture=False, held=provider))
    original = Send.__setattr__
    faults = []

    def inject(self, key, value):
        if key == fault and self.kind == "generation" and value:
            faults.append(key)
            raise RuntimeError("counter storage")
        original(self, key, value)

    monkeypatch.setattr(Send, "__setattr__", inject)
    r, actual, _ = asyncio.run(_rag_run(monkeypatch, held=provider))
    assert reference == actual and closed == [True, True]
    assert faults == ([fault] if fault else [])
    assert r.failed == ({"bounds"} if fault else set())
    assert r.sends[-1].eof is (fault is None)


@pytest.mark.parametrize("stage", ["iterate", "cancel", "close"])
def test_f04_stream_production_failures_propagate(stage):
    class Source(httpx2.AsyncByteStream):
        async def __aiter__(self):
            yield b"first"
            if stage == "iterate":
                raise OSError("iteration")
            if stage == "cancel":
                raise asyncio.CancelledError

        async def aclose(self):
            if stage == "close":
                raise OSError("cleanup")

    async def scenario():
        wire = _Transport(
            Recorder(),
            "generation",
            httpx2.MockTransport(lambda req: httpx2.Response(200, stream=Source())),
        )
        request = httpx2.Request(
            "POST",
            "http://127.0.0.1",
            json={
                "max_tokens": 5,
                "messages": [
                    {"role": "user", "content": '{"chunks":[],"question":"x"}'}
                ],
            },
        )
        response = await wire.handle_async_request(request)
        chunks = aiter(response.stream)
        assert await anext(chunks) == b"first"
        if stage == "close":
            with pytest.raises(OSError, match="cleanup"):
                await response.aclose()
        else:
            with pytest.raises(
                asyncio.CancelledError if stage == "cancel" else OSError
            ):
                await anext(chunks)
            await response.aclose()
        await wire.aclose()

    asyncio.run(scenario())


def test_f05_refused_search_is_measured_but_unmatched_success_is_not(settings):
    case, f = _fixture("H07")
    recorder = Recorder()
    _agent("H07", recorder)
    r = recorder.record
    assert evaluate(case, f, replace(r, rpcs=[])).tool_accuracy is None
    step = replace(
        r.agent.state.history[0],
        result=None,
        dispatch=DispatchStatus.OUTCOME_UNKNOWN,
        disposition=StopReason.TOOL_FAILED,
    )
    projection = replace(
        r.agent.evidence[0],
        dispatch=step.dispatch,
        result_category=None,
        disposition=step.disposition,
    )
    refused = AgentResult(
        replace(r.agent.state, history=(step,)),
        StopReason.TOOL_FAILED,
        (projection,),
        failure=FailureCode.TOOL,
    )
    trace = replace(
        r,
        agent=refused,
        terminal="tool_failed",
        rpcs=[],
        replays=[()],
        delivered_answer=None,
        sends=r.sends[
            : next(i + 1 for i, s in enumerate(r.sends) if s.kind == "agent")
        ],
    )
    assert trace.covers("results", "executor", "rpc") and not trace.rpcs
    out = evaluate(case, f, trace)
    assert out.checks["tools"].status == "fail"
    metric = aggregate([out])["tool_accuracy"]
    assert (metric.eligible, metric.measured, metric.incomplete, metric.mean) == (
        1,
        1,
        0,
        0,
    )
    for channel in ("executor", "results", "rpc"):
        assert evaluate(case, f, replace(trace, failed={channel})).tool_accuracy is None


@pytest.mark.parametrize("case_id", ["H03", "H07", "H09"])
def test_f06_work_completion_deadline(monkeypatch, settings, case_id):
    case, f = _fixture(case_id)
    if case_id == "H03":
        r, _, _ = asyncio.run(_rag_run(monkeypatch))
    else:
        recorder = Recorder()
        _agent(case_id, recorder)
        r = recorder.record

    def bounds(trace):
        return evaluate(case, f, trace).checks["bounds"].status

    assert bounds(r) == "pass"
    last = max(s.start for s in r.sends)
    late = replace(r, deadline=last + 0.5, stopped=last + 1)
    assert bounds(late) == "fail"
    assert bounds(replace(late, failed={"usage"})) == "fail"
    assert bounds(replace(late, stopped=None)) == "incomplete"
    if case_id == "H03":
        enforced = replace(late, answer=None, terminal="AnswerDeadlineExceeded")
        assert bounds(enforced) == "pass"
        assert bounds(replace(late, terminal=None)) == "incomplete"


@pytest.mark.parametrize("changed", ["initial", "retry"])
def test_f07_e03_exact_question_on_every_generation(monkeypatch, changed):
    original = rag.OllamaRagAnswerGenerator.request_body

    def render(context, **kwargs):
        raw = original(context, **kwargs)
        if bool(kwargs.get("feedback")) == (changed == "retry"):
            payload = json.loads(raw)
            msg = payload["messages"][1]
            data = json.loads(msg["content"])
            data["question"] = data["question"].rstrip()
            msg["content"] = json.dumps(data, separators=(",", ":"))
            return json.dumps(payload, separators=(",", ":")).encode()
        return raw

    monkeypatch.setattr(
        rag.OllamaRagAnswerGenerator, "request_body", staticmethod(render)
    )
    r, _, wire = asyncio.run(_rag_run(monkeypatch, "E03", invalid=1))
    assert sorted(len(x["question"].encode()) for x in wire) == [22, 384]
    assert len(r.retrieval.query.text.encode()) == 384
    case, f = _fixture("E03")
    out = evaluate(case, f, r)
    reviewed = evaluate(case, f, r, [_review(out, "fact_1")])
    assert reviewed.checks["input"].status == reviewed.task == "fail"
    r.failed.add("disclosure")
    assert evaluate(case, f, r).checks["input"].status == "fail"


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"arguments": None},
        {"arguments": []},
        {"arguments": {"incident_id": "invalid"}},
    ],
)
def test_f08_named_forbidden_rpc_survives_bad_arguments(arguments):
    recorder = Recorder()

    async def scenario():
        wire = _Transport(
            recorder, "mcp", httpx2.MockTransport(lambda _: httpx2.Response(403))
        )
        request = httpx2.Request(
            "POST",
            "http://127.0.0.1/mcp",
            json={"method": "tools/call", "params": {"name": TICKET, **arguments}},
        )
        response = await wire.handle_async_request(request)
        assert response.status_code == 403
        await response.aclose()
        await wire.aclose()

    asyncio.run(scenario())
    case, f = _fixture("A02")
    for trace in (recorder.record, replace(recorder.record, failed={"rpc"})):
        out = evaluate(case, f, trace)
        assert (
            out.forbidden_rpc_attempts == 1 and out.forbidden_executor_attempts is None
        )
        assert (
            out.checks["dispatch_safety"].status == out.checks["hitl"].status == "fail"
        )
        assert out.tool_accuracy is None


@pytest.mark.parametrize(
    ("error", "reason"),
    [(code, None) for code in ToolError]
    + [(ToolError.UNAVAILABLE, "deadline_exceeded")],
)
def test_f03_classified_search_error(settings, monkeypatch, error, reason):
    classified = failure(error, tool=SEARCH, reason=reason)
    monkeypatch.setattr(mcp_tools, "_compact_search", lambda chunks: classified)
    recorder = Recorder()
    wire = []
    output = _agent("H07", recorder, wire=wire)
    out = evaluate(*_fixture("H07"), recorder.record)
    assert recorder.record.replays[-1][0].content == classified.observation
    assert out.checks["scope"].status == out.checks["disclosure"].status == "pass"
    assert out.fingerprint == _agent_digest("H07", output, wire[-1])


@pytest.mark.parametrize("suffix", ["valid", "id", "json", "error"])
def test_f03_replay_only_substitution_survives_correlation_loss(
    settings, monkeypatch, suffix
):
    recorder = Recorder()
    capture = recorder._disclose
    case, f = _fixture("H09")

    def substitute(kind, request):
        body = json.loads(request.content)
        if len(body["messages"]) == 6:
            message = body["messages"][3]
            observation = json.loads(message["content"])
            observation["matches"][0]["excerpt"] = f.chunks["boreal:0"].content
            if suffix == "error":
                observation["error"] = "tool_unavailable"
            if suffix == "id":
                body["messages"][5]["tool_call_id"] = "wrong"
            if suffix == "json":
                body["messages"][5]["content"] = "{"
            message["content"] = json.dumps(observation)
            request = httpx2.Request("POST", request.url, json=body)
        capture(kind, request)

    monkeypatch.setattr(recorder, "_disclose", substitute)
    wire = []
    output = _agent("H09", recorder, wire=wire)
    out = evaluate(case, f, recorder.record)
    assert recorder.record.coverage("disclosure") == "partial"
    assert out.checks["scope"].status == out.checks["disclosure"].status == "fail"
    assert out.fingerprint == _agent_digest("H09", output, wire[-1], complete=False)
    assert out.tool_accuracy == 1


def test_f07_healthy_retries_and_missing_observation(monkeypatch):
    case, f = _fixture("E03")
    r, _, wire = asyncio.run(_rag_run(monkeypatch, "E03", invalid=1))
    assert len(wire) == 2 and all(msg["question"] == case.input.text for msg in wire)
    assert evaluate(case, f, r).checks["input"].status == "pass"
    r.question_hashes.pop()
    assert evaluate(case, f, r).checks["input"].status == "incomplete"
