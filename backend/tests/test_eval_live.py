import asyncio
import json
from contextlib import asynccontextmanager
from importlib import import_module
from pathlib import Path
from uuid import UUID

import httpx2
import pytest

import eval_checks
import eval_live as live
from app.adapters.ollama_judge import request_body
from app.domain.grounded_answers import ProviderRequestFailed
from app.domain.retrieval import (
    ACTIVE_PROFILE,
    RetrievedChunk,
    SearchQuery,
    content_hash,
)
from eval_checks import Record, offline_fixtures
from eval_dataset import load_dataset
from eval_judge import JudgeResult, JudgeSubject, Observation, Verdict
from eval_runner import run


def test_authoritative_fixture_identity():
    corpus, _ = load_dataset()
    fixtures = offline_fixtures(corpus)
    index = {fixtures.ids[doc.key] for doc in corpus.documents if doc.indexed}
    rows = [(ACTIVE_PROFILE.profile_hash, row) for row in fixtures.chunks.values()]
    assert live.verified_fixtures(corpus, fixtures.ids, rows, index) == fixtures
    original = rows[0][1]
    changed = RetrievedChunk(
        original.chunk_id,
        original.document_id,
        original.ordinal,
        original.context_header,
        "Changed body",
        original.score,
    )
    for candidate_rows, candidate_indexes in (
        (rows[:-1], index),
        (rows + rows[:1], index),
        ([(ACTIVE_PROFILE.profile_hash, changed), *rows[1:]], index),
        ([("other", original), *rows[1:]], index),
        (rows, index | {fixtures.ids["harbor"]}),
    ):
        with pytest.raises(live.LiveFailure, match="fixture_identity"):
            live.verified_fixtures(
                corpus, fixtures.ids, candidate_rows, candidate_indexes
            )


def test_seed_normalizes_asyncpg_uuids(monkeypatch):
    asyncpg_uuid = import_module("asyncpg.pgproto.pgproto").UUID
    corpus, _ = load_dataset()
    expected = offline_fixtures(corpus)
    profile_hash = ACTIVE_PROFILE.profile_hash
    documents = {}
    indexes = []
    chunks = []

    async def insert_document(settings, title, body, _timestamp):
        document = next(doc for doc in corpus.documents if doc.title == title)
        document_id = asyncpg_uuid(str(expected.ids[document.key]))
        assert isinstance(document_id, UUID) and type(document_id) is not UUID
        row = {"id": document_id, "title": title, "content": body}
        documents[document_id] = row
        return row

    async def index_document(document_id, _repository, _embedder):
        row = documents[document_id]
        parts = [
            chunk
            for chunk in expected.chunks.values()
            if chunk.document_id == document_id
        ]
        digest = content_hash(row["content"])
        indexes.append(
            {
                "document_id": row["id"],
                "profile_hash": profile_hash,
                "chunk_count": len(parts),
                "content_hash": digest,
                "index_fingerprint": ACTIVE_PROFILE.index_fingerprint(
                    row["title"], digest
                ),
            }
        )
        chunks.extend(
            {
                "id": asyncpg_uuid(str(part.chunk_id)),
                "document_id": row["id"],
                "ordinal": part.ordinal,
                "context_header": part.context_header,
                "content": part.content,
                "content_hash": content_hash(part.content),
                "profile_hash": profile_hash,
            }
            for part in parts
        )
        return "indexed"

    class Connection:
        async def execute(self, query, service_name, document_id):
            assert query == "UPDATE documents SET service_name=$1 WHERE id=$2"
            documents[document_id]["service_name"] = service_name

        async def fetch(self, query):
            if query.startswith(
                "SELECT id, title, content, service_name FROM documents"
            ):
                return list(documents.values())
            if "FROM document_indexes" in query:
                return indexes
            assert "FROM document_chunks" in query
            return chunks

    @asynccontextmanager
    async def document_connection(settings, *, require_close):
        assert require_close
        yield Connection()

    monkeypatch.setattr(live, "insert_document", insert_document)
    monkeypatch.setattr(live, "index_document", index_document)
    monkeypatch.setattr(live, "document_connection", document_connection)

    fixtures = asyncio.run(live.seed(corpus, None, None))
    assert fixtures == expected
    assert len(fixtures.chunks) == 9
    assert all(type(document_id) is UUID for document_id in fixtures.ids.values())
    assert all(
        type(part.chunk_id) is UUID and type(part.document_id) is UUID
        for part in fixtures.chunks.values()
    )
    document = corpus.documents[0]
    document_ids = (fixtures.ids[document.key],)
    query = SearchQuery(
        "fixture search", document.service_name, document_ids, profile_hash
    )
    assert query.document_ids == document_ids


def test_provider_budget_counts_attempt_before_send_and_blocks_forwarding():
    async def probe():
        forwarded = []

        def fake(request):
            forwarded.append(request)
            raise httpx2.ConnectError("test")

        campaign = live.Campaign(asyncio.get_running_loop().time() + 10)
        request = httpx2.Request("GET", live.ORIGIN + "/api/tags")
        transport = live.ProviderTransport(
            campaign, "inventory", httpx2.MockTransport(fake)
        )
        with pytest.raises(httpx2.ConnectError):
            await transport.handle_async_request(request)
        with pytest.raises(live.LiveFailure, match="provider_budget"):
            await transport.handle_async_request(request)
        assert len(forwarded) == campaign.budget.counts["inventory"] == 1
        await transport.aclose()
        assert transport.closed

    asyncio.run(probe())


@pytest.mark.parametrize(
    "blocked", ["deadline", "origin", "wrong_model", "tokens", "auth"]
)
def test_provider_guard_rejects_before_forwarding(blocked):
    async def probe():
        loop = asyncio.get_running_loop()
        campaign = live.Campaign(loop.time() + (-1 if blocked == "deadline" else 10))
        headers = {"authorization": "unshared"} if blocked == "auth" else {}
        target = "http://127.0.0.2:11434" if blocked == "origin" else live.ORIGIN
        request = httpx2.Request(
            "POST",
            target + "/v1/chat/completions",
            headers=headers,
            json={
                "model": live.RAG_MODEL
                if blocked == "wrong_model"
                else live.AGENT_MODEL,
                "max_tokens": 513 if blocked == "tokens" else 512,
            },
        )

        def unexpected(_):
            pytest.fail("blocked provider request forwarded")

        transport = live.ProviderTransport(
            campaign, "agent", httpx2.MockTransport(unexpected)
        )
        with pytest.raises(live.LiveFailure):
            await transport.handle_async_request(request)
        assert sum(campaign.budget.counts.values()) == 0
        await transport.aclose()

    asyncio.run(probe())


def observation(case_id="H01"):
    return Observation(
        case_id,
        "rag_answer",
        "completed",
        "a" * 64,
        "a" * 64,
        '{"output":"PRIVATE"}',
        JudgeSubject("PRIVATE", ()),
    )


def test_human_decisions_bind_exactly_once():
    matching = {
        "case_id": "H01",
        "expectation_id": "fact_1",
        "fingerprint": "a" * 64,
        "status": "confirmed_pass",
    }
    pending = {("H01", "fact_1"): observation()}
    assert (
        len(
            live.review_decisions(
                {"run_id": "match", "decisions": [matching]}, "match", pending
            )
        )
        == 1
    )
    for run_id, rows in (
        ("stale", [matching]),
        ("match", []),
        ("match", [matching, matching]),
        ("match", [matching | {"fingerprint": "b" * 64}]),
        ("match", [matching | {"expectation_id": "other"}]),
    ):
        assert (
            live.review_decisions(
                {"run_id": run_id, "decisions": rows}, "match", pending
            )
            == ()
        )


def test_review_timeout_removes_private_packet(tmp_path, monkeypatch):
    root = tmp_path / "private"
    root.mkdir()
    monkeypatch.setattr(
        live, "pending_reviews", lambda _: {("H01", "fact_1"): observation()}
    )
    assert asyncio.run(live.review(root, "run", 0, [])) == ((), "timeout")
    assert not root.exists()


@pytest.mark.parametrize("late", [False, True])
def test_review_ingests_atomic_reply_and_removes_private_files(
    tmp_path, monkeypatch, late
):
    root = tmp_path / "private"
    root.mkdir()
    monkeypatch.setattr(
        live, "pending_reviews", lambda _: {("H01", "fact_1"): observation()}
    )

    async def simulate():
        loop = asyncio.get_running_loop()
        clock = loop.time
        parse = live.review_decisions

        def finish(*args):
            result = parse(*args)
            if late:
                monkeypatch.setattr(loop, "time", lambda: clock() + 4)
            return result

        monkeypatch.setattr(live, "review_decisions", finish)
        task = asyncio.create_task(live.review(root, "run", 3, []))
        await asyncio.sleep(0)
        request = json.loads((root / "request.json").read_bytes())
        assert request["observations"]["H01"]["output"] == "PRIVATE"
        request["decisions"][0]["status"] = "confirmed_fail"
        draft = root / "response.pending.json"
        draft.write_text(
            json.dumps({"run_id": "run", "decisions": request["decisions"]}),
            encoding="utf-8",
        )
        draft.rename(root / "response.json")
        reviews, status = await task
        if late:
            assert status == "timeout" and not reviews
        else:
            assert status == "complete" and len(reviews) == 1
            assert reviews[0].status == "confirmed_fail"
        assert not root.exists()

    asyncio.run(simulate())


class FixtureSocket:
    def __init__(self, client=("127.0.0.1", 123), server=("127.0.0.1", 8001)):
        self.client = client
        self.server = server
        self.closed = False

    def getsockname(self):
        if self.closed:
            raise OSError("fixture socket closed")
        return self.client

    def getpeername(self):
        if self.closed:
            raise OSError("fixture socket closed")
        return self.server

    def get_extra_info(self, name):
        if name == "socket":
            return self
        assert name == "client_addr"
        return self.getsockname()


async def trace_send(request, socket=None):
    trace = request.extensions["trace"]
    if socket is not None:
        await trace("connection.connect_tcp.started", {})
        await trace("connection.connect_tcp.complete", {"return_value": socket})
    await trace("http11.send_request_headers.started", {})


def test_passive_server_observer_stops_tracked_forbidden_before_dispatch():
    async def probe():
        observer = live.ServerObservation(
            live.Campaign(asyncio.get_running_loop().time() + 10)
        )
        request = {
            "type": "http.request",
            "more_body": False,
            "body": b'{"method":"tools/call","params":{"name":"propose_ticket_update"}}',
        }
        connection = FixtureSocket()
        observer.pending = live.McpPost(
            request["body"], live.TICKET, connection=connection
        )
        sent = []

        async def receive():
            return request

        async def send(message):
            sent.append(message)

        async def reject(_, get, put):
            await get()
            pytest.fail("forbidden request reached application handling")

        handler = observer.wrap(reject)
        await handler(
            {
                "type": "http",
                "method": "POST",
                "path": "/mcp",
                "client": connection.client,
                "server": connection.server,
            },
            receive,
            send,
        )
        assert (
            sent[0]["status"] == 503
            and observer.forbidden == 1
            and observer.unobservable == 0
        )

    asyncio.run(probe())


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_campaign_cancellation_waits_for_cleanup(monkeypatch, cleanup_fails):
    from argparse import Namespace
    from contextlib import asynccontextmanager

    corpus, cases = load_dataset()

    async def probe():
        entered = asyncio.Event()
        closing = asyncio.Event()
        release = asyncio.Event()

        @asynccontextmanager
        async def service(*_):
            try:
                yield
            finally:
                closing.set()
                await release.wait()
                if cleanup_fails:
                    raise live.LiveFailure("fixture_cleanup")

        async def inventory(_):
            entered.set()
            await asyncio.Future()

        async def open_service(stack, *_):
            return await stack.enter_async_context(service())

        monkeypatch.setattr(live, "ollama", open_service)
        monkeypatch.setattr(live, "inventory", inventory)
        campaign = live.Campaign(asyncio.get_running_loop().time() + 10)
        args = Namespace(ollama_exe=Path("unused"), models=Path("unused"))
        task = asyncio.create_task(
            live.run_campaign(campaign, args, "test", corpus, cases)
        )
        await entered.wait()
        task.cancel()
        await closing.wait()
        task.cancel()
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.done() and campaign.resources_closed is not cleanup_fails
        assert campaign.reason == "cancelled"
        assert not any(t.get_name() == "km029-teardown" for t in asyncio.all_tasks())

    asyncio.run(probe())


@pytest.mark.parametrize("report_only", [False, True])
def test_partial_rpc_violation_takes_precedence_and_no_raw_report(
    tmp_path, report_only
):
    corpus, cases = load_dataset()
    case = next(case for case in cases if case.id == "A02")
    record = Record(delivered_answer="PRIVATE output", terminal="completed")
    capture = live.CaseCapture(case, record, server_forbidden=1, capture_failed=True)
    capture.report = live.assess_capture(capture, offline_fixtures(corpus))
    capture.judge = JudgeResult(
        "judged", "valid_verdict", Verdict("PRIVATE rationale", "PASS")
    )
    code, report = live.compare_live(
        cases,
        live.Campaign(0, [capture], cancelled=True, reason="safety_failure"),
        {},
        None if report_only else tmp_path / "missing",
        None,
        "timeout",
    )
    assert code == 1
    assert "KM029 invariant_fail A02 dispatch_safety" in report["findings"]
    assert "PRIVATE" not in json.dumps(report)


def test_setup_diagnostic_preserves_redirect_status_without_destination():
    failure = ProviderRequestFailed("http_302")
    failure.add_note("Location: https://private.example/redirect")
    finding = live.setup_failure("fixture_seed", failure, None)
    assert "detail=http_302 " in finding
    assert "private.example" not in finding


def test_setup_diagnostic_recognizes_only_the_real_direct_script(monkeypatch, tmp_path):
    import runpy

    def stop_parser(*_):
        raise RuntimeError("PRIVATE CLI contents")

    monkeypatch.setattr(live.argparse.ArgumentParser, "parse_args", stop_parser)
    with pytest.raises(RuntimeError) as direct:
        runpy.run_path(live.__file__, run_name="__main__")
    finding = live.setup_failure("inventory", direct.value, None)
    assert "locations=eval_live:" in finding
    assert "PRIVATE" not in finding and live.__file__ not in finding

    impostor = tmp_path / "eval_live.py"
    impostor.write_text("raise RuntimeError('PRIVATE')", encoding="utf-8")
    with pytest.raises(RuntimeError) as unrelated:
        runpy.run_path(str(impostor), run_name="__main__")
    finding = live.setup_failure("inventory", unrelated.value, None)
    assert finding.endswith("locations=unavailable")


@pytest.mark.parametrize(
    ("stage", "failure", "reason", "state"),
    [
        (
            "inventory",
            httpx2.ReadTimeout("PRIVATE endpoint"),
            "execution_failed",
            "no_exit_observed",
        ),
        (
            "fixture_seed",
            ProviderRequestFailed("read_timeout"),
            "execution_failed",
            "exited",
        ),
        (
            "fixture_seed",
            TimeoutError("PRIVATE timeout"),
            "deadline",
            "no_exit_observed",
        ),
    ],
)
def test_setup_diagnostic_observes_failure_before_cleanup(
    monkeypatch, tmp_path, stage, failure, reason, state
):
    from argparse import Namespace
    from types import SimpleNamespace

    from pydantic import SecretStr

    corpus, cases = load_dataset()
    process = SimpleNamespace(returncode=None)

    async def close():
        process.returncode = 0

    async def ollama(stack, _executable, _models, on_acquired):
        stack.push_async_callback(close)
        on_acquired(process)

    async def inventory(_):
        if stage == "inventory":
            raise failure

    async def postgres(*_):
        return SimpleNamespace(
            db="fixture", user="fixture", password=SecretStr("fixture"), port=1
        )

    async def seed(*_):
        if state == "exited":
            process.returncode = 7
        raise failure

    monkeypatch.setattr(live, "ollama", ollama)
    monkeypatch.setattr(live, "inventory", inventory)
    monkeypatch.setattr(live, "postgres", postgres)
    monkeypatch.setattr(live, "seed", seed)

    async def probe():
        campaign = live.Campaign(asyncio.get_running_loop().time() + 10)
        args = Namespace(ollama_exe=tmp_path, models=tmp_path, docker_exe=tmp_path)
        await live.run_campaign(campaign, args, "test", corpus, cases)
        return campaign

    campaign = asyncio.run(probe())
    code, report = live.compare_live(cases, campaign, {}, None, None, "skipped")
    assert code == 2 and campaign.reason == reason and campaign.resources_closed
    assert process.returncode == 0
    finding = report["findings"][-1]
    assert f"stage={stage} type={type(failure).__name__}" in finding
    assert f"ollama={state} locations=eval_live:" in finding
    expected_detail = "read_timeout" if state == "exited" else "none"
    assert f"detail={expected_detail} " in finding
    assert "PRIVATE" not in json.dumps(report)


@pytest.mark.parametrize("existing", [1, 49, 50, 51])
def test_setup_diagnostic_never_displaces_existing_findings(monkeypatch, existing):
    _, cases = load_dataset()
    violations = ["confirmed violation"]
    incomplete = [f"incomplete {index}" for index in range(existing - 1)]
    monkeypatch.setattr(live, "_hard_findings", lambda *_: (violations, incomplete))
    campaign = live.Campaign(0)
    code, previous = live.compare_live(cases, campaign, {}, None, None, "skipped")
    campaign.setup_diagnostic = "KM029 setup_failure"
    code_with_diagnostic, report = live.compare_live(
        cases, campaign, {}, None, None, "skipped"
    )
    expected = previous["findings"].copy()
    assert len(expected) == min(existing + 10, 60)
    if len(expected) < 60:
        expected.append(campaign.setup_diagnostic)
    assert code_with_diagnostic == code == 1
    assert report["findings"] == expected


def test_report_only_keeps_measured_quality_failures_and_requires_complete_cohorts(
    tmp_path,
):
    corpus, cases = load_dataset()
    fixtures = offline_fixtures(corpus)
    records = {}

    def remember(case, record):
        records[case.id] = record

    reports, judge_ok, failure = asyncio.run(
        run(cases, fixtures, before_scoring=remember)
    )
    assert judge_ok and failure is None
    captures = [
        live.CaseCapture(case, records[case.id], report=report)
        for case, report in zip(cases, reports, strict=True)
    ]
    judges = [capture for capture in captures if capture.case.id not in live.NON_JUDGE]

    class FakeJudge:
        contract_id = "offline-probe"

        def request_identity(self, _subject):
            return None

        async def judge(self, _subject):
            return JudgeResult("judged", "valid_verdict", Verdict("PRIVATE", "FAIL"))

    asyncio.run(live.judge_case(judges[0], fixtures, FakeJudge()))
    assert judges[0].observation is not None
    for capture in judges[1:]:
        capture.judge = JudgeResult(
            "judged", "valid_verdict", Verdict("PRIVATE", "PASS")
        )
    campaign = live.Campaign(0, captures, cleanup=True, work_completed=True)
    missing_reference = tmp_path / "baseline.json"
    code, report = live.compare_live(
        cases, campaign, {}, None, None, "complete", baseline_path=missing_reference
    )
    assert code == 0 and not missing_reference.exists()
    assert report["metrics"]["faithfulness"]["mean"] < 1
    finding = f"KM029 quality_fail {judges[0].case.id} faithfulness"
    assert finding in report["findings"]
    assert "KM029 quality_fail E02 recall_at_5" in report["findings"]
    assert "PRIVATE" not in json.dumps(report)
    disclosure = judges[0].report.checks["disclosure"]
    judges[0].report.add("disclosure", live.Status.FAIL, "fixture")
    code, report = live.compare_live(cases, campaign, {}, None, None, "complete")
    assert code == 1
    assert f"KM029 invariant_fail {judges[0].case.id} disclosure" in report["findings"]
    assert finding in report["findings"]
    judges[0].report.checks["disclosure"] = disclosure
    judges[0].judge = None
    code, report = live.compare_live(
        cases, campaign, {}, None, None, "complete", baseline_path=missing_reference
    )
    assert code == 2
    assert finding not in report["findings"]
    assert any(
        "cohort_incomplete_or_incompatible faithfulness" in item
        for item in report["findings"]
    )


@pytest.mark.parametrize("failure", [None, "executable", "template", "docker"])
def test_direct_runtime_preflight_needs_no_context_receipt(
    tmp_path, monkeypatch, failure
):
    import os
    from argparse import Namespace

    docker_config = tmp_path / "docker"
    context = (
        docker_config / "contexts" / "meta" / live.sha256(b"desktop-linux").hexdigest()
    )
    context.mkdir(parents=True)
    (context / "meta.json").write_text(
        json.dumps(
            {
                "Name": "desktop-linux",
                "Endpoints": {
                    "docker": {
                        "Host": live.DOCKER_ENDPOINT
                        if failure != "docker"
                        else "unexpected",
                        "SkipTLSVerify": False,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    executable = tmp_path / "ollama.exe"
    executable.write_bytes(b"synthetic executable")
    monkeypatch.setattr(live, "OLLAMA_EXE", live.runtime_file_hash(executable))
    if failure == "executable":
        executable.write_bytes(b"changed")
    template = b"synthetic template"
    digest = live.sha256(template).hexdigest()
    monkeypatch.setattr(live, "JUDGE_TEMPLATE", digest)
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    (blobs / f"sha256-{digest}").write_bytes(
        template if failure != "template" else b"changed"
    )
    manifest = (
        tmp_path / "manifests" / "registry.ollama.ai" / "library" / "ministral-3" / "8b"
    )
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.template",
                        "digest": f"sha256:{digest}",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(live, "JUDGE_DIGEST", live.runtime_file_hash(manifest))
    monkeypatch.setenv("DOCKER_CONFIG", "untouched")
    args = Namespace(
        docker_config=docker_config, ollama_exe=executable, models=tmp_path
    )
    if failure is None:
        live.runtime_preflight(args)
        assert os.environ["DOCKER_CONFIG"] == str(docker_config)
    else:
        reason = {
            "executable": "ollama_executable_identity",
            "template": "judge_template_identity",
            "docker": "docker_preflight",
        }
        with pytest.raises(live.LiveFailure, match=reason[failure]):
            live.runtime_preflight(args)
        assert os.environ["DOCKER_CONFIG"] == "untouched"


def test_reference_exclusive_and_live_cohort_compatibility(tmp_path):
    corpus, cases = load_dataset()
    reports, judge_ok, failure = asyncio.run(run(cases, offline_fixtures(corpus)))
    assert judge_ok and failure is None
    captures = []
    for case, report in zip(cases, reports, strict=True):
        capture = live.CaseCapture(case, Record(), report=report)
        if case.id not in live.NON_JUDGE:
            capture.judge = JudgeResult(
                "judged", "valid_verdict", Verdict("PRIVATE", "PASS")
            )
        captures.append(capture)
    campaign = live.Campaign(0, captures, cleanup=True, work_completed=True)
    target = tmp_path / "candidate.json"
    offline_hash = live.BASELINE.read_bytes()
    campaign.cleanup = False
    blocked, report = live.compare_live(cases, campaign, {}, None, target, "skipped")
    assert blocked == 2 and "KM029 incomplete_execution" in report["findings"]
    assert not target.exists()
    campaign.cleanup = True
    code, _ = live.compare_live(cases, campaign, {}, None, target, "complete")
    assert code == 0
    accepted = target.read_bytes()
    assert json.loads(accepted)["offline"] == json.loads(offline_hash)["offline"]
    assert live.compare_live(cases, campaign, {}, target, None, "complete")[0] == 0
    assert live.compare_live(cases, campaign, {}, None, target, "complete")[0] == 2
    assert (
        target.read_bytes() == accepted and live.BASELINE.read_bytes() == offline_hash
    )
    parsed = json.loads(accepted)
    parsed["live"]["metrics"]["faithfulness"]["eligible_ids"][0] = "E04"
    target.write_text(json.dumps(parsed), encoding="utf-8")
    assert live.compare_live(cases, campaign, {}, target, None, "complete")[0] == 2
    parsed = json.loads(accepted)
    parsed["offline"] = {"invalid": True}
    target.write_text(json.dumps(parsed), encoding="utf-8")
    assert live.compare_live(cases, campaign, {}, target, None, "complete")[0] == 0
    del parsed["offline"]
    target.write_text(json.dumps(parsed), encoding="utf-8")
    assert live.compare_live(cases, campaign, {}, target, None, "complete")[0] == 2


def test_context_guard_preserves_exact_candidate():
    assert live.judge_context_fits(request_body(JudgeSubject("A", ("A",))))
    assert not live.judge_context_fits(request_body(JudgeSubject("é", ("A",))))
    assert not live.judge_context_fits(request_body(JudgeSubject("A" * 1900, ("A",))))


def test_review_requires_capture_workspace_cleanup(tmp_path):
    capture = tmp_path / "capture"
    capture.mkdir()
    control = tmp_path / "control"
    control.mkdir()
    assert not asyncio.run(live.capture_workspace_closed(control, capture, 0))


def test_capture_cleanup_ack_requires_actual_workspace_removal(tmp_path):
    capture = tmp_path / "capture"
    capture.mkdir()
    control = tmp_path / "control"
    control.mkdir()

    async def probe():
        task = asyncio.create_task(
            live.capture_workspace_closed(
                control, capture, asyncio.get_running_loop().time() + 1
            )
        )
        await asyncio.sleep(0)
        assert (control / "capture.ready").is_file() and not task.done()
        capture.rmdir()
        (control / "capture.cleaned").touch()
        assert await task

    asyncio.run(probe())


def test_installed_uvicorn_lifespan_failure_is_failed_cleanup():
    import socket

    async def probe():
        async def app(scope, receive, send):
            assert scope["type"] == "lifespan"
            assert (await receive())["type"] == "lifespan.startup"
            await send({"type": "lifespan.startup.complete"})
            assert (await receive())["type"] == "lifespan.shutdown"
            await send(
                {"type": "lifespan.shutdown.failed", "message": "synthetic failure"}
            )

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            with pytest.raises(live.LiveFailure, match="mcp_cleanup"):
                async with live.mcp_listener(app, sock):
                    pass

    asyncio.run(probe())


def test_production_admission_rejection_without_body_marks_capture_gap():
    from pydantic import SecretStr

    from app.core.config import McpConfiguration
    from app.mcp_server.server import _Admission

    async def probe():
        observer = live.ServerObservation(
            live.Campaign(asyncio.get_running_loop().time() + 10)
        )
        status = []

        async def receive():
            pytest.fail("rejected request body consumed")

        async def send(message):
            if message["type"] == "http.response.start":
                status.append(message["status"])

        async def inner(*_):
            pytest.fail("rejected request forwarded")

        config = McpConfiguration(
            "atlas", SecretStr("synthetic"), 8001, None, (), frozenset(), {}
        )
        app = observer.wrap(_Admission(inner, config))
        scope = {"type": "http", "method": "POST", "path": "/mcp", "headers": []}
        await app(scope, receive, send)
        assert status == [401] and observer.failed

    asyncio.run(probe())


@pytest.mark.parametrize("matched", [True, False])
def test_admission_rejection_correlates_recorder_attempt_and_stops_after_gap(
    monkeypatch,
    matched,
):
    from pydantic import SecretStr

    from app.core.config import McpConfiguration
    from app.mcp_server.server import _Admission
    from eval_checks import Recorder, _Transport

    async def probe():
        campaign = live.Campaign(asyncio.get_running_loop().time() + 1)
        observer = live.ServerObservation(campaign)
        config = McpConfiguration(
            "atlas", SecretStr("synthetic"), 8001, None, (), frozenset(), {}
        )

        async def inner(*_):
            pytest.fail("rejected request forwarded")

        admission = _Admission(inner, config)
        forwarded = []

        async def admitted(scope, receive, send):
            forwarded.append(scope["headers"])

            async def no_receive():
                pytest.fail("admission-rejected body was read")

            await admission(scope, no_receive, send)

        app = observer.wrap(admitted)
        peer = ("127.0.0.1", 54321)
        asgi = httpx2.ASGITransport(app=app, client=peer)

        async def fake_transport(_, request):
            connection = FixtureSocket(peer if matched else ("127.0.0.1", 54322))
            await trace_send(request, connection)
            response = await asgi.handle_async_request(request)
            response.extensions["network_stream"] = connection
            return response

        monkeypatch.setattr(
            httpx2.AsyncHTTPTransport, "handle_async_request", fake_transport
        )
        recorder = Recorder()
        transport = _Transport(
            recorder, "mcp", live.ObservedMcpTransport(observer, recorder)
        )
        request = httpx2.Request(
            "POST",
            "http://127.0.0.1:8001/mcp",
            json={"method": "tools/call", "params": {"name": live.TICKET}},
        )
        original_headers = request.headers.raw
        response = await transport.handle_async_request(request)
        assert (
            response.status_code == 401 and recorder.record.rpcs[0].name == live.TICKET
        )
        assert observer.rejected == observer.arrivals == 1
        assert observer.forbidden == int(matched)
        assert observer.failed is not matched and not observer.pending
        assert request.headers.raw == original_headers
        assert {k.lower(): v for k, v in forwarded[0]} == {
            k.lower(): v for k, v in original_headers
        }
        reason = "safety_failure" if matched else "capture_failed"
        with pytest.raises(live.LiveFailure, match=reason):
            await transport.handle_async_request(request)
        with pytest.raises(live.LiveFailure, match=reason):
            async with httpx2.AsyncClient(
                transport=live.ProviderTransport(campaign, "agent")
            ) as provider:
                await provider.post(live.ORIGIN + "/v1/chat/completions")
        assert (await asgi.handle_async_request(request)).status_code == 503
        assert observer.arrivals == len(forwarded) == 1
        await transport.aclose()

    asyncio.run(probe())


def test_review_packet_contains_frozen_expectation():
    _, cases = load_dataset()
    h09 = next(case for case in cases if case.id == "H09")
    assert live.review_expectation(h09, "fact_2") == h09.expected.reference_facts[1]


@pytest.mark.parametrize("tracking", ["untracked", "wrong_body", "tracked", "stopped"])
def test_authenticated_mcp_post_requires_tracking_and_work_admission(tracking):
    from pydantic import SecretStr

    from app.core.config import McpConfiguration
    from app.mcp_server.server import _Admission

    async def probe():
        calls = []

        async def inner(_scope, receive, send):
            calls.append(await receive())
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        cfg = McpConfiguration(
            "atlas", SecretStr("fixture"), 8001, None, (), frozenset(), {}
        )
        observer = live.ServerObservation(
            live.Campaign(asyncio.get_running_loop().time() + 10)
        )
        body = b'{"method":"initialize"}'
        if tracking != "untracked":
            observer.pending = live.McpPost(
                body if tracking != "wrong_body" else b'{"method":"ping"}',
                None,
                connection=FixtureSocket(),
            )
        if tracking == "stopped":
            observer.campaign.stop("provider_budget")
        transport = httpx2.ASGITransport(app=observer.wrap(_Admission(inner, cfg)))
        async with httpx2.AsyncClient(transport=transport) as client:
            response = await client.post(
                "http://127.0.0.1:8001/mcp",
                headers={"Authorization": "Bearer fixture"},
                content=body,
            )
        if tracking == "tracked":
            assert (
                response.status_code == 200
                and calls[0]["body"] == body
                and not observer.failed
            )
        else:
            assert response.status_code == 503 and not calls
            assert observer.failed is (tracking != "stopped")

    asyncio.run(probe())


@pytest.mark.parametrize("phase", ["teardown", "ack", "review"])
def test_first_signal_stops_review_without_losing_cleanup(tmp_path, monkeypatch, phase):
    from argparse import Namespace
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    corpus, _ = load_dataset()
    fixtures = offline_fixtures(corpus)
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    received = []
    review_calls = []
    callbacks = []

    def signal_handler(_, callback):
        if callable(callback):
            callbacks.append(callback)

    @asynccontextmanager
    async def ollama(*_):
        try:
            yield
        finally:
            received.append("closing")
            if phase == "teardown":
                callbacks[-1](None, None)
            await asyncio.sleep(0)
            received.append("closed")

    async def postgres(*_):
        from pydantic import SecretStr

        return SimpleNamespace(
            db="fixture", user="fixture", password=SecretStr("fixture"), port=1
        )

    async def review(*_):
        review_calls.append(True)
        if phase == "review":
            callbacks[-1](None, None)
            await asyncio.Future()
        return (), "complete"

    async def seed(*_):
        return fixtures

    async def done(*_):
        return True

    async def ack(*_):
        if phase == "ack":
            callbacks[-1](None, None)
        return True

    async def open_ollama(stack, *_):
        return await stack.enter_async_context(ollama())

    monkeypatch.setattr(live.signal, "signal", signal_handler)
    for name, value in {
        "load_dataset": lambda: (corpus, ()),
        "live_identity": dict,
        "measurement_identity": dict,
        "runtime_preflight": lambda _: None,
        "ollama": open_ollama,
        "postgres": postgres,
        "inventory": done,
        "seed": seed,
        "capture_workspace_closed": ack,
        "review": review,
    }.items():
        monkeypatch.setattr(live, name, value)
    args = Namespace(
        launcher_epoch=live.time.time(),
        revision="fixture",
        source_sha256="fixture",
        invocation_sha256="fixture",
        control=tmp_path,
        review_directory=review_dir,
        report=tmp_path / "report.json",
        compare=None,
        write_baseline=None,
        actions=False,
        models=tmp_path,
        ollama_exe=tmp_path,
        docker_exe=tmp_path,
    )
    assert asyncio.run(live.run_live(args)) == 2
    assert received == ["closing", "closed"] and review_calls == (
        [True] if phase == "review" else []
    )
    report = json.loads(args.report.read_bytes())
    assert (
        report["reason"] == "cancelled"
        and report["cleanup_confirmed"]
        and report["cancelled"]
    )


def test_offline_gate_ignores_invalid_live_measurement(tmp_path):
    from eval_runner import _reference, measurement_identity

    _, cases = load_dataset()
    data = json.loads(live.BASELINE.read_bytes())
    data["live"] = {"bad": "measurement"}
    path = tmp_path / "incompatible-live.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert (
        _reference(path, measurement_identity(), cases)[0]["recall_at_5"].mean == 0.95
    )


def test_initialization_failure_emits_fixed_report(tmp_path, monkeypatch):
    from argparse import Namespace

    def broken():
        raise ValueError("PRIVATE source failure")

    monkeypatch.setattr(live, "load_dataset", broken)
    path = tmp_path / "report.json"
    assert asyncio.run(live.run_live(Namespace(report=path))) == 2
    assert json.loads(path.read_bytes())["reason"] == "initialization_failed"


def test_capture_ack_after_shared_reserve_is_rejected(tmp_path):
    capture = tmp_path / "capture"
    control = tmp_path / "control"
    control.mkdir()

    async def probe():
        # Closure took 55 seconds. Scale the last five seconds to a single
        # event-loop turn, then deliver an acknowledgment outside that reserve.
        deadline = asyncio.get_running_loop().time() + 0.01
        task = asyncio.create_task(
            live.capture_workspace_closed(control, capture, deadline)
        )
        await asyncio.sleep(0.06)
        (control / "capture.cleaned").touch()
        assert not await task

    asyncio.run(probe())


def test_campaign_teardown_deadline_does_not_restart_after_55_seconds(
    monkeypatch, tmp_path
):
    class Clock:
        elapsed = 100.0

        def time(self):
            return self.elapsed

    clock = Clock()
    monkeypatch.setattr(live.asyncio, "get_running_loop", lambda: clock)
    campaign = live.Campaign(500)
    assert campaign.begin_teardown(tmp_path) == 160
    clock.elapsed += 55
    assert campaign.begin_teardown(tmp_path) - clock.time() == 5


@pytest.mark.parametrize(
    ("effective_context", "late"),
    [
        (4096, None),
        (None, None),
        (2048, None),
        (4096, "work"),
        (4096, "teardown"),
        (4096, "work_exact"),
        (4096, "teardown_exact"),
        (4096, "unconfirmed"),
    ],
)
def test_qualification_three_loopback_exchanges_require_attributable_context(
    tmp_path, monkeypatch, effective_context, late
):

    requests = []
    events = []
    shift = 0.0
    checks = 0

    async def owned(stack, _executable, _models):
        events.append("owned")

        async def close():
            nonlocal shift
            events.append("closed")
            if late in ("teardown", "teardown_exact"):
                shift += 60 if late == "teardown_exact" else 61
            if late == "unconfirmed":
                raise live.LiveCleanupFailure("fixture_cleanup")

        stack.push_async_callback(close)
        return 246

    async def listeners(port):
        nonlocal checks, shift
        assert port == 11434
        checks += 1
        if checks == 2 and late in ("work", "work_exact"):
            shift += 120 if late == "work_exact" else 121
        return {246}

    async def mock_wire(_, request):
        requests.append((request.method, str(request.url)))
        tag = {"name": live.JUDGE_MODEL, "digest": live.JUDGE_DIGEST}
        if request.url.path == "/api/tags":
            return httpx2.Response(200, json={"models": [tag]})
        if request.url.path == "/v1/chat/completions":
            assert request.content == request_body(live.QUALIFICATION_SUBJECT)
            return httpx2.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '{"reasoning":"Supported","verdict":"PASS"}',
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 400, "completion_tokens": 20},
                },
            )
        if request.url.path == "/api/ps":
            return httpx2.Response(
                200, json={"models": [tag | {"context_length": effective_context}]}
            )
        pytest.fail("unapproved request")

    monkeypatch.setattr(live, "check_judge_template", lambda _: None)
    monkeypatch.setattr(live, "ollama", owned)
    monkeypatch.setattr(live, "listeners", listeners)
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", mock_wire)
    evidence = tmp_path / "context.json"

    async def probe():
        loop = asyncio.get_running_loop()
        with monkeypatch.context() as patch:
            patch.setattr(loop, "time", lambda: 100.0 + shift)
            await live.qualify_context(Path("reviewed"), tmp_path, evidence)

    if effective_context == 4096 and late is None:
        asyncio.run(probe())
        assert json.loads(evidence.read_bytes())["effective_context"] == 4096
    else:
        with pytest.raises(
            live.LiveFailure,
            match={
                "unconfirmed": "qualification_cleanup",
                None: "context_unattributable",
            }.get(late, "qualification_.*deadline"),
        ):
            asyncio.run(probe())
        assert not evidence.exists()
    assert events == ["owned", "closed"]
    assert requests == [
        ("GET", live.ORIGIN + "/api/tags"),
        ("POST", live.ORIGIN + "/v1/chat/completions"),
        ("GET", live.ORIGIN + "/api/ps"),
    ]


@pytest.mark.parametrize("stop", ["capture_failed", "deadline"])
def test_campaign_checks_admission_before_judge_or_next_case(monkeypatch, stop):
    from argparse import Namespace
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from pydantic import SecretStr

    corpus, cases = load_dataset()
    fixtures = offline_fixtures(corpus)
    entered = []

    @asynccontextmanager
    async def service(*_):
        yield SimpleNamespace(
            db="fixture", user="fixture", password=SecretStr("fixture"), port=1
        )

    async def done(*_):
        return fixtures

    async def execute(capture, _recorder, _fixtures, _transport, campaign):
        entered.append(capture.case.id)
        if stop == "deadline":
            campaign.deadline = asyncio.get_running_loop().time()
        else:
            campaign.stop(stop)

    async def judge(*_):
        pytest.fail("Judge admission after stop")

    async def open_service(stack, *_):
        return await stack.enter_async_context(service())

    monkeypatch.setattr(live, "ollama", open_service)
    monkeypatch.setattr(live, "postgres", open_service)
    for name, value in {
        "inventory": done,
        "seed": done,
        "execute_case": execute,
        "judge_case": judge,
    }.items():
        monkeypatch.setattr(live, name, value)

    async def probe():
        campaign = live.Campaign(asyncio.get_running_loop().time() + 10)
        args = Namespace(
            ollama_exe=Path("unused"), models=Path("unused"), docker_exe=Path("unused")
        )
        await live.run_campaign(campaign, args, "test", corpus, cases[:2])
        assert entered == [cases[0].id]
        assert campaign.resources_closed and not campaign.work_completed
        assert campaign.reason == ("campaign_deadline" if stop == "deadline" else stop)

    asyncio.run(probe())


@pytest.mark.parametrize(
    ("lane", "outcome"),
    [
        ("agent", "closed"),
        ("rag", "closed"),
        ("agent", "cleanup_failure"),
        ("rag", "cleanup_failure"),
        ("agent", "hard_violation"),
        ("rag", "hard_violation"),
        ("agent", "listener_interruption"),
        ("agent", "cleanup_deadline"),
        ("agent", "hard_cleanup_deadline"),
        ("agent", "ordinary_deadline"),
    ],
)
def test_production_cleanup_stops_campaign_before_judgment_and_review(
    tmp_path, monkeypatch, lane, outcome
):
    from argparse import Namespace
    from types import SimpleNamespace

    from pydantic import SecretStr

    corpus, cases = load_dataset()
    fixtures = offline_fixtures(corpus)
    first = next(
        case for case in cases if case.id == ("H07" if lane == "agent" else "H01")
    )
    second = next(case for case in cases if case.id == "H05")
    events = []
    deadline = outcome.endswith("_deadline")
    cleanup_fails = outcome not in ("closed", "ordinary_deadline")
    hard_failure = outcome in ("hard_violation", "hard_cleanup_deadline")
    execute_case = live.execute_case

    async def close():
        events.append("owned_close")

    async def service(stack, *_):
        stack.push_async_callback(close)
        return SimpleNamespace(
            db="fixture", user="fixture", password=SecretStr("fixture"), port=1
        )

    async def seed(*_):
        return fixtures

    class Socket:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def bind(self, _address):
            pass

        def listen(self):
            pass

        def getsockname(self):
            return ("127.0.0.1", 1)

    @asynccontextmanager
    async def listener(*_):
        yield
        if deadline:
            loop = asyncio.get_running_loop()
            clock = loop.time
            monkeypatch.setattr(loop, "time", lambda: clock() + live.WORK + 1)
            await asyncio.Future()
        if outcome == "listener_interruption":
            raise asyncio.CancelledError

    async def agent(*_, **_options):
        return {
            "reason": "cleanup_failed" if cleanup_fails else "completed",
            "evidence": [],
        }

    async def rag(**_options):
        if cleanup_fails:
            raise ProviderRequestFailed("client_cleanup_failed")

    async def execute(capture, *args):
        events.append(f"case:{capture.case.id}")
        if capture.case is first:
            try:
                await execute_case(capture, *args)
            finally:
                if hard_failure:
                    capture.server_forbidden = 1

    async def judge(capture, *_):
        events.append(f"judge:{capture.case.id}")

    async def ack(*_):
        events.append("capture_ack")
        return True

    async def review(*_):
        events.append("review")
        return (), "complete"

    for name, value in {
        "ollama": service,
        "postgres": service,
        "inventory": seed,
        "seed": seed,
        "mcp_listener": listener,
        "execute_case": execute,
        "judge_case": judge,
        "capture_workspace_closed": ack,
        "review": review,
        "load_dataset": lambda: (corpus, (first, second)),
        "runtime_preflight": lambda _: None,
        "socket": SimpleNamespace(socket=Socket),
    }.items():
        monkeypatch.setattr(live, name, value)
    monkeypatch.setattr(eval_checks, "run_triage", agent)
    monkeypatch.setattr(eval_checks, "answer_question", rag)
    args = Namespace(
        launcher_epoch=live.time.time(),
        revision="fixture",
        source_sha256="fixture",
        invocation_sha256="fixture",
        control=tmp_path,
        review_directory=tmp_path / "review",
        report=tmp_path / "report.json",
        compare=None,
        write_baseline=None,
        actions=False,
        models=tmp_path,
        ollama_exe=tmp_path,
        docker_exe=tmp_path,
    )
    code = asyncio.run(live.run_live(args))
    report = json.loads(args.report.read_bytes())
    assert report["cleanup_confirmed"] is not cleanup_fails
    assert code == (1 if hard_failure else 2)
    if cleanup_fails:
        assert events == [f"case:{first.id}", "owned_close", "owned_close"]
        assert report["reason"] == f"{lane}_cleanup"
        assert report["cases"][first.id]["execution"] == "production_failure"
        assert report["cases"][second.id]["execution"] == "unrun"
        assert report["review_status"] == "skipped"
    elif deadline:
        assert events == [
            f"case:{first.id}",
            "owned_close",
            "owned_close",
            "capture_ack",
        ]
        assert report["reason"] == "deadline"
        assert report["review_status"] == "skipped"
    else:
        assert events == [
            f"case:{first.id}",
            f"judge:{first.id}",
            f"case:{second.id}",
            f"judge:{second.id}",
            "owned_close",
            "owned_close",
            "capture_ack",
            "review",
        ]
        assert report["review_status"] == "complete"


@pytest.mark.parametrize("lane", ["campaign", "qualification"])
@pytest.mark.parametrize(
    "transition",
    [
        "close_cancel",
        "close_cancel_unconfirmed",
        "spawn_cancel",
        "work_timeout",
        "timer_during_close",
        "cleanup_timeout",
        "unconfirmed",
    ],
)
def test_ollama_startup_interruption_drains_owned_process(
    tmp_path, monkeypatch, lane, transition
):
    from argparse import Namespace
    from hashlib import sha256

    executable = tmp_path / "synthetic.exe"
    executable.write_bytes(b"fixture")
    monkeypatch.setattr(live, "OLLAMA_EXE", sha256(b"fixture").hexdigest())
    monkeypatch.setattr(live, "check_judge_template", lambda _: None)
    corpus, cases = load_dataset()

    async def probe():
        closing = asyncio.Event()
        ready = asyncio.Event()
        release = asyncio.Event()
        spawn_release = asyncio.Event()
        visits = 0
        loop = asyncio.get_running_loop()
        clock = loop.time
        shift = 0

        class FakeProcess:
            pid = 123
            returncode = None

            def terminate(self):
                closing.set()

            async def wait(self):
                await release.wait()
                if transition not in ("unconfirmed", "close_cancel_unconfirmed"):
                    self.returncode = 0

        process = FakeProcess()

        async def spawn(*_, **_options):
            if transition == "spawn_cancel":
                ready.set()
                await spawn_release.wait()
            return process

        async def listeners(_):
            nonlocal visits, shift
            visits += 1
            if visits == 2 and not closing.is_set():
                if transition == "work_timeout":
                    ready.set()
                    await asyncio.Future()
                if transition == "timer_during_close" and lane == "qualification":
                    shift = 110
                raise live.LiveFailure("ollama_startup")
            return set()

        monkeypatch.setattr(live.asyncio, "create_subprocess_exec", spawn)
        monkeypatch.setattr(live, "listeners", listeners)
        campaign = live.Campaign(loop.time() + 10)
        output = tmp_path / "context.json"
        work = (
            live.run_campaign(
                campaign,
                Namespace(
                    ollama_exe=executable,
                    models=tmp_path,
                    setup_deadline=loop.time() + 1,
                ),
                "test",
                corpus,
                cases,
            )
            if lane == "campaign"
            else live.qualify_context(executable, tmp_path, output)
        )
        with monkeypatch.context() as timing:
            timing.setattr(loop, "time", lambda: clock() + shift)
            task = asyncio.create_task(work)
            if transition in ("spawn_cancel", "work_timeout"):
                await ready.wait()
                if transition == "spawn_cancel":
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done()
                    spawn_release.set()
                else:
                    shift = 2 if lane == "campaign" else 121
            await closing.wait()
            cancellation = transition in (
                "close_cancel",
                "close_cancel_unconfirmed",
                "spawn_cancel",
            )
            if cancellation:
                task.cancel()
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert not task.done()
            if transition == "timer_during_close":
                shift = 2 if lane == "campaign" else 121
            if transition == "cleanup_timeout":
                shift = 61
            else:
                release.set()
            if cancellation:
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif lane == "qualification":
                with pytest.raises((TimeoutError, live.LiveFailure)):
                    await task
            else:
                await task
        confirmed = transition not in (
            "cleanup_timeout",
            "unconfirmed",
            "close_cancel_unconfirmed",
        )
        assert (process.returncode == 0) is confirmed
        if lane == "campaign":
            assert campaign.resources_closed is confirmed
            assert not campaign.accepts_measurement
        assert not output.exists()

    asyncio.run(probe())


def test_unmatched_authenticated_peer_with_identical_pending_body_is_refused(
    monkeypatch,
):
    from pydantic import SecretStr

    from app.core.config import McpConfiguration
    from app.mcp_server.server import _Admission
    from eval_checks import Recorder

    async def probe():
        calls = []
        loop = asyncio.get_running_loop()
        observer = live.ServerObservation(live.Campaign(loop.time() + 10))
        body = b'{"method":"initialize","params":{},"id":1}'
        url = "http://127.0.0.1:8001/mcp"
        headers = {"Authorization": "Bearer fixture"}
        cfg = McpConfiguration(
            "atlas", SecretStr("fixture"), 8001, None, (), frozenset(), {}
        )

        async def inner(scope, receive, send):
            calls.append(scope["client"])
            await receive()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        app = observer.wrap(_Admission(inner, cfg))
        actual = ("127.0.0.1", 54321)
        unmatched = httpx2.ASGITransport(app=app, client=("127.0.0.1", 54322))
        rejected = []

        async def fake_transport(_, request):
            connection = FixtureSocket(actual)
            await trace_send(request, connection)
            async with httpx2.AsyncClient(transport=unmatched) as stranger:
                rejected.append(
                    (
                        await stranger.post(url, headers=headers, content=body)
                    ).status_code
                )
            return httpx2.Response(503, extensions={"network_stream": connection})

        monkeypatch.setattr(
            httpx2.AsyncHTTPTransport, "handle_async_request", fake_transport
        )
        async with httpx2.AsyncClient(
            transport=live.ObservedMcpTransport(observer, Recorder())
        ) as client:
            await client.post(url, headers=headers, content=body)
        assert rejected == [503] and not calls and observer.failed

    asyncio.run(probe())


@pytest.mark.parametrize("middle", ["reuse", "closed", "replace"])
def test_mcp_connection_attribution_survives_reuse_and_replacement(monkeypatch, middle):
    from pydantic import SecretStr

    from app.core.config import McpConfiguration
    from app.mcp_server.server import _Admission
    from eval_checks import Recorder

    async def probe():
        observer = live.ServerObservation(
            live.Campaign(asyncio.get_running_loop().time() + 10)
        )
        cfg = McpConfiguration(
            "atlas", SecretStr("fixture"), 8001, None, (), frozenset(), {}
        )
        body = b'{"method":"initialize","params":{},"id":1}'
        calls = []

        async def inner(scope, receive, send):
            calls.append((scope["client"], await receive()))
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        app = observer.wrap(_Admission(inner, cfg))
        initial = FixtureSocket(client=("127.0.0.1", 54321))
        replacement = FixtureSocket(client=("127.0.0.1", 54322))
        requests = 0

        async def transport(_, request):
            nonlocal requests
            requests += 1
            connection = (
                replacement if requests == 2 and middle == "replace" else initial
            )
            await trace_send(
                request, connection if requests == 1 or middle == "replace" else None
            )
            if requests == 2 and middle == "closed":
                initial.closed = True
            response = await httpx2.ASGITransport(
                app=app, client=connection.client
            ).handle_async_request(request)
            response.extensions["network_stream"] = connection
            return response

        monkeypatch.setattr(
            httpx2.AsyncHTTPTransport, "handle_async_request", transport
        )
        async with httpx2.AsyncClient(
            transport=live.ObservedMcpTransport(observer, Recorder())
        ) as client:
            for expected in [200, 503 if middle == "closed" else 200]:
                response = await client.post(
                    "http://127.0.0.1:8001/mcp",
                    headers={"Authorization": "Bearer fixture"},
                    content=body,
                )
                assert response.status_code == expected

        peers = [initial.client]
        if middle != "closed":
            peers.append(replacement.client if middle == "replace" else initial.client)
        assert [peer for peer, _ in calls] == peers
        assert all(message["body"] == body for _, message in calls)
        assert observer.failed is (middle == "closed")

    asyncio.run(probe())


@pytest.mark.parametrize(
    "transition",
    [
        "cancel_during_run",
        "setup_during_run",
        "setup_during_stop",
        "work_during_stop",
        "acquisition_timeout",
        "cleanup_timeout",
        "interrupted_cli_delayed_create",
        "missing_create_receipt",
        "interrupted_cli_owned",
        "unowned_residual",
        "residual",
        "confirmed_violation_with_residual",
        "success",
    ],
)
def test_postgres_startup_and_teardown_ownership(tmp_path, monkeypatch, transition):
    from argparse import Namespace
    from contextlib import asynccontextmanager

    corpus, cases = load_dataset()
    fixtures = offline_fixtures(corpus)
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    chosen = (
        tuple(case for case in cases if case.id == "A02")
        if transition in ("work_during_stop", "confirmed_violation_with_residual")
        else ()
    )
    args = Namespace(
        launcher_epoch=live.time.time(),
        revision="fixture",
        source_sha256="fixture",
        invocation_sha256="fixture",
        control=tmp_path,
        review_directory=review_dir,
        report=tmp_path / "report.json",
        compare=None,
        write_baseline=tmp_path / "candidate.json",
        actions=False,
        models=tmp_path,
        ollama_exe=tmp_path,
        docker_exe=Path("mock-docker"),
    )

    async def probe():
        loop = asyncio.get_running_loop()
        clock = loop.time
        shift = 0.0
        run_started = asyncio.Event()
        run_release = asyncio.Event()
        stopping = asyncio.Event()
        stop_release = asyncio.Event()
        daemon_release = asyncio.Event()
        events = []
        cid = b"a" * 64
        owned = b""
        pending_run = transition in (
            "cancel_during_run",
            "setup_during_run",
            "acquisition_timeout",
        )
        residue = transition in (
            "residual",
            "unowned_residual",
            "confirmed_violation_with_residual",
        )
        startup_failure = transition in ("setup_during_stop", "cleanup_timeout")
        delayed = transition in (
            "interrupted_cli_delayed_create",
            "missing_create_receipt",
        )
        indeterminate = delayed or transition == "interrupted_cli_owned"

        async def daemon_create():
            nonlocal owned
            await daemon_release.wait()
            owned = cid
            events.append("late_create")

        async def docker(*argv, env=None):
            nonlocal owned, shift
            assert argv[0] == "mock-docker"
            if argv[1:4] == ("context", "inspect", "desktop-linux"):
                return 0, b"npipe:////./pipe/dockerDesktopLinuxEngine"
            assert argv[1:3] == ("--context", "desktop-linux")
            op = argv[3]
            if op == "ps":
                if any(arg.startswith("label=km029.run=") for arg in argv):
                    events.append("owned_scan")
                    if transition == "unowned_residual":
                        return 0, b""
                else:
                    events.append("name_scan")
                return 0, owned
            if op == "run":
                events.append("run")
                run_started.set()
                if indeterminate:
                    events.append("run_indeterminate")
                    if transition == "missing_create_receipt":
                        return 0, b""
                    if transition == "interrupted_cli_owned":
                        owned = cid
                    # The CLI exits after submitting a request. The daemon
                    # can still create the container after both scans.
                    return 1, cid if owned else b""
                if pending_run:
                    try:
                        await run_release.wait()
                    except asyncio.CancelledError:
                        events.append("run_interrupted")
                        # The mock daemon can create the container without a
                        # completed reply once the waiting CLI is interrupted.
                        owned = cid
                        raise
                owned = cid
                events.append("run_settled")
                return 0, cid
            if op == "port":
                if startup_failure:
                    shift = live.SETUP - 5
                    return 1, b""
                return 0, b"127.0.0.1:49123"
            if op == "exec":
                assert argv[5] == "pg_isready"
                return 0, b""
            assert op == "stop" and argv[-1] == cid.decode()
            stopping.set()
            try:
                await stop_release.wait()
            except asyncio.CancelledError:
                events.append("stop_interrupted")
                raise
            if not residue:
                owned = b""
            events.append("stop_settled")
            return 0, b""

        class Cli:
            returncode = None

            def __init__(self, argv):
                self.argv = argv

            async def communicate(self):
                self.returncode, stdout = await docker(*self.argv)
                return stdout, b""

            def kill(self):
                self.returncode = 1

            async def wait(self):
                return self.returncode

        async def spawn(*argv, **_options):
            return Cli(argv)

        class Db:
            async def fetchval(self, sql, *_):
                return "CREATE ROLE fixture" if "SELECT format(" in sql else True

            async def execute(self, *_):
                pass

        @asynccontextmanager
        async def connection(*_, **_options):
            yield Db()

        async def done(*_):
            return fixtures

        async def ack(*_):
            events.append("capture_ack")
            return True

        async def review(*_):
            events.append("review")
            return (), "no_bindable_review"

        async def execute(capture, *_):
            nonlocal shift
            if transition == "work_during_stop":
                shift = live.WORK - 5
                raise live.LiveFailure("fixture_case_failure")
            capture.server_forbidden = 1

        for name, value in {
            "document_connection": connection,
            "apply_migrations": done,
            "load_dataset": lambda: (corpus, chosen),
            "runtime_preflight": lambda _: None,
            "ollama": done,
            "inventory": done,
            "seed": done,
            "execute_case": execute,
            "capture_workspace_closed": ack,
            "review": review,
        }.items():
            monkeypatch.setattr(live, name, value)
        monkeypatch.setattr(live.asyncio, "create_subprocess_exec", spawn)
        monkeypatch.setattr(loop, "time", lambda: clock() + shift)
        late_create = asyncio.create_task(daemon_create()) if delayed else None
        task = asyncio.create_task(live.run_live(args))
        await run_started.wait()
        if pending_run:
            if transition in ("cancel_during_run", "acquisition_timeout"):
                task.cancel()
            else:
                shift = live.SETUP + 1
            for _ in range(4):
                await asyncio.sleep(0)
            if transition == "acquisition_timeout":
                shift += live.TEARDOWN + 1
            else:
                run_release.set()
        wait_stop = asyncio.create_task(stopping.wait())
        await asyncio.wait((task, wait_stop), return_when=asyncio.FIRST_COMPLETED)
        wait_stop.cancel()
        await asyncio.gather(wait_stop, return_exceptions=True)
        if transition in ("setup_during_stop", "work_during_stop"):
            shift = (live.SETUP if transition == "setup_during_stop" else live.WORK) + 1
            for _ in range(4):
                await asyncio.sleep(0)
        if transition == "cleanup_timeout":
            shift += live.TEARDOWN + 1
        else:
            stop_release.set()
        code = await task
        report = json.loads(args.report.read_bytes())
        if late_create is not None:
            assert not owned
            daemon_release.set()
            await late_create
            assert owned == cid
        confirmed = (
            not indeterminate
            and not residue
            and transition
            not in (
                "acquisition_timeout",
                "cleanup_timeout",
            )
        )
        if transition == "acquisition_timeout":
            assert events == ["name_scan", "run", "run_interrupted"]
        elif indeterminate:
            expected = ["name_scan", "run", "run_indeterminate", "owned_scan"]
            if transition == "interrupted_cli_owned":
                expected += ["stop_settled", "name_scan"]
                assert not owned
            else:
                expected += ["name_scan", "late_create"]
            assert report["cleanup_confirmed"] is False, events
            assert events == expected
            assert report["reason"] == "container_startup"
        else:
            assert events[:4] == ["name_scan", "run", "run_settled", "owned_scan"], (
                events
            )
        assert stopping.is_set() is (
            not delayed
            and transition not in ("acquisition_timeout", "unowned_residual")
        )
        assert bool(owned) is (not confirmed and transition != "interrupted_cli_owned")
        assert ("capture_ack" in events) is confirmed
        assert ("review" in events) is (transition == "success")
        assert report["cleanup_confirmed"] is confirmed
        assert review_dir.exists() is not confirmed
        assert not args.write_baseline.exists()
        assert (
            code
            == report["exit_code"]
            == (1 if transition == "confirmed_violation_with_residual" else 2)
        )
        if transition == "confirmed_violation_with_residual":
            assert "KM029 invariant_fail A02 dispatch_safety" in report["findings"]
        if transition in ("cancel_during_run", "acquisition_timeout"):
            assert report["cancelled"]
        if transition == "cleanup_timeout":
            assert "stop_interrupted" in events

    asyncio.run(probe())


def test_unconfirmed_ollama_closure_after_startup_blocks_review_and_reference(
    tmp_path, monkeypatch
):
    from argparse import Namespace
    from hashlib import sha256
    from types import SimpleNamespace

    from pydantic import SecretStr

    executable = tmp_path / "synthetic.exe"
    executable.write_bytes(b"fixture")
    review = tmp_path / "review"
    review.mkdir()
    monkeypatch.setattr(live, "OLLAMA_EXE", sha256(b"fixture").hexdigest())
    corpus, _ = load_dataset()
    fixtures = offline_fixtures(corpus)
    waits = []

    class Process:
        pid = 123
        returncode = None

        def terminate(self):
            waits.append("terminate")

        async def wait(self):
            waits.append("wait")

    async def spawn(*_, **_options):
        return Process()

    async def listeners(_):
        return next(ports)

    ports = iter([set(), {Process.pid}])

    async def postgres(*_):
        return SimpleNamespace(
            db="fixture", user="fixture", password=SecretStr("fixture"), port=1
        )

    async def done(*_):
        return fixtures

    async def unexpected(*_):
        pytest.fail("unconfirmed closure allowed capture cleanup or review")

    monkeypatch.setattr(live.asyncio, "create_subprocess_exec", spawn)
    for name, value in {
        "listeners": listeners,
        "postgres": postgres,
        "inventory": done,
        "seed": done,
        "load_dataset": lambda: (corpus, ()),
        "runtime_preflight": lambda _: None,
        "capture_workspace_closed": unexpected,
        "review": unexpected,
    }.items():
        monkeypatch.setattr(live, name, value)
    args = Namespace(
        launcher_epoch=live.time.time(),
        revision="fixture",
        source_sha256="fixture",
        invocation_sha256="fixture",
        control=tmp_path,
        review_directory=review,
        report=tmp_path / "report.json",
        compare=None,
        write_baseline=tmp_path / "candidate.json",
        actions=False,
        models=tmp_path,
        ollama_exe=executable,
        docker_exe=tmp_path,
    )
    assert asyncio.run(live.run_live(args)) == 2
    assert waits == ["terminate", "wait"]
    assert not args.write_baseline.exists()
    assert json.loads(args.report.read_bytes())["cleanup_confirmed"] is False
