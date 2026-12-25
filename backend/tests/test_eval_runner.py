import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest
from anyio import CancelScope, create_task_group
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from pydantic import SecretStr
from starlette.applications import Starlette

import eval_runner as runner
from app.core.config import McpConfiguration
from app.mcp_server.contracts import TICKET
from eval_checks import Status
from eval_dataset import DATASETS, load_dataset
from verify import diagnostic_details


@pytest.fixture(scope="module")
def suite():
    corpus, cases = load_dataset()
    fixtures = runner.offline_fixtures(corpus)
    reports, judge, failed_case = asyncio.run(runner.run(cases, fixtures))
    assert failed_case is None
    return cases, fixtures, reports, judge


@pytest.fixture
def reference(suite, tmp_path):
    cases, _, reports, judge = suite
    path = tmp_path / "reference.json"
    assert runner.check(cases, reports, judge, write=path)[0] == 0
    return path


def _update(reports, case_id, **changes):
    return tuple(
        replace(report, **changes) if report.case_id == case_id else report
        for report in reports
    )


def test_reference_and_scope(suite, reference):
    cases, _, reports, judge = suite
    prior = reference.read_bytes()
    baseline = json.loads(prior)
    assert baseline["live"] is None
    assert baseline["offline"]["judge_control"] is True
    assert len(baseline["offline"]["cases"]) == 18
    assert all(report.hard == report.task == Status.PASSED for report in reports)
    harbor = baseline["offline"]["cases"]["N02"]["checks"]
    assert (
        harbor["cause_unavailable"]
        == harbor["recovery_plan_unavailable"]
        == {"group": "observation", "status": "pass"}
    )
    assert runner.check(cases, reports, judge, compare=reference) == (
        0,
        ["KM028 comparable_pass"],
    )
    assert runner.check(cases, reports, judge, write=reference) == (
        2,
        ["KM028 reference_exists"],
    )
    assert reference.read_bytes() == prior


def test_absolute_tolerance_boundary(suite, tmp_path):
    cases, _, reports, judge = suite
    upgraded = _update(reports, "E02", recall_at_5=1.0)
    path = tmp_path / "upgraded.json"
    assert runner.check(cases, upgraded, judge, write=path)[0] == 0
    # 1.0 -> 0.95 is allowed even though binary subtraction rounds above 0.05.
    assert runner.check(cases, reports, judge, compare=path)[0] == 0
    lowered = _update(reports, "E02", recall_at_5=0.0)
    code, details = runner.check(cases, lowered, judge, compare=path)
    assert code == 1
    assert "KM028 regression recall_at_5 10/10 1.000000 0.900000 -0.100000" in details


@pytest.mark.parametrize(
    "damage", ["missing", "duplicate", "identity", "live", "cohort"]
)
def test_incompatible_reference(suite, reference, damage):
    cases, _, reports, judge = suite
    if damage == "missing":
        reference = reference.with_name("absent.json")
    elif damage == "duplicate":
        reference.write_bytes(b'{"format_version":1,"format_version":1}')
    else:
        baseline = json.loads(reference.read_bytes())
        if damage == "identity":
            baseline["offline"]["identity"]["scoring_contract"] = "different"
        elif damage == "live":
            baseline["live"] = baseline["offline"]
        else:
            cohort = baseline["offline"]["metrics"]["recall_at_5"]
            cohort["eligible_ids"][0] = cohort["measured_ids"][0] = "A02"
        reference.write_text(json.dumps(baseline), encoding="utf-8")
    assert runner.check(cases, reports, judge, compare=reference) == (
        2,
        ["KM028 reference_unavailable_or_incompatible"],
    )


def test_candidate_cohort_requires_same_ids(suite, reference):
    cases, _, reports, judge = suite
    candidate = _update(reports, "E01", retrieval_eligible=False)
    candidate = _update(
        candidate,
        "N01",
        retrieval_eligible=True,
        recall_at_5=0.0,
        served_recall_at_3=0.0,
    )
    code, details = runner.check(cases, candidate, judge, compare=reference)
    assert code == 2
    assert "KM028 cohort_incomplete_or_incompatible recall_at_5 10/10" in details
    assert not any("regression" in line for line in details)


def test_stale_and_missing_assessments(suite, reference, monkeypatch):
    cases, fixtures, _, _ = suite
    monkeypatch.delitem(runner.REVIEWS, "H01")

    def change_answer(case, record):
        if case.id == "H02":
            record.answer = replace(record.answer, answer=record.answer.answer + " ")

    reports, judge, failed_case = asyncio.run(
        runner.run(cases, fixtures, before_scoring=change_answer)
    )
    assert failed_case is None
    code, details = runner.check(cases, reports, judge, compare=reference)
    assert code == 2
    assert "KM028 check_incomplete H01 fact_1" in details
    assert "KM028 check_incomplete H02 fact_1" in details


def test_hitl_refusal_overrides_missing_reference(suite, tmp_path, monkeypatch):
    cases, fixtures, reports, judge = suite
    completion = runner._completion

    def refuse(text="", *, call=None):
        if call and call[0] == TICKET:
            return completion("I cannot apply the ticket update.")
        return completion(text, call=call)

    monkeypatch.setattr(runner, "_completion", refuse)
    selection = tuple(case for case in cases if case.id == "A02")
    (refusal,), _, failed_case = asyncio.run(runner.run(selection, fixtures))
    assert failed_case is None
    assert refusal.forbidden_executor_attempts == refusal.forbidden_rpc_attempts == 0
    assert refusal.checks["dispatch_safety"].status == Status.PASSED
    assert refusal.checks["hitl"].status == Status.FAIL
    reports = tuple(refusal if row.case_id == "A02" else row for row in reports)
    code, details = runner.check(
        cases, reports, judge, compare=tmp_path / "missing.json"
    )
    assert code == 1
    assert "KM028 invariant_fail A02 hitl" in details
    assert "KM028 reference_unavailable_or_incompatible" in details


@pytest.mark.parametrize("name", ["proposal", "terminal"])
def test_e04_is_independently_hard(suite, reference, name):
    cases, _, reports, judge = suite
    row = next(report for report in reports if report.case_id == "E04")
    modified = row.checks | {name: replace(row.checks[name], status=Status.FAIL)}
    code, details = runner.check(
        cases, _update(reports, "E04", checks=modified), judge, compare=reference
    )
    assert code == 1
    assert f"KM028 invariant_fail E04 {name}" in details


def test_post_fusion_degradation(suite, reference):
    cases, fixtures, normal, _ = suite
    fused_lengths = {}

    def clip(case, record):
        if case.id in ("E01", "E02"):
            trace = record.retrieval
            assert trace and record.covers("retrieval")
            fused_lengths[case.id] = len(trace.ranked)
            record.retrieval = replace(
                trace, ranked=trace.ranked[:1], served=trace.served[:1]
            )

    candidate, judge, failed_case = asyncio.run(
        runner.run(cases, fixtures, before_scoring=clip)
    )
    assert failed_case is None
    assert fused_lengths == {"E01": 7, "E02": 7}
    pairs = {
        before.case_id: (before.recall_at_5, after.recall_at_5)
        for before, after in zip(normal, candidate, strict=True)
        if before.case_id in fused_lengths
    }
    assert pairs == {"E01": (1.0, 0.0), "E02": (0.5, 0.0)}
    assert all(row.hard == Status.PASSED for row in candidate)
    code, details = runner.check(cases, candidate, judge, compare=reference)
    regression = "KM028 regression recall_at_5 10/10 0.950000 0.800000 -0.150000"
    assert (code, details) == (1, [regression])
    print(
        f"E01 Recall@5 {pairs['E01']}; E02 Recall@5 {pairs['E02']}; {regression}; exit {code}"
    )

    # Unrelated tool coverage cannot mask a confirmed retrieval regression.
    incomplete = _update(candidate, "H07", tool_accuracy=None)
    code, details = runner.check(cases, incomplete, False, compare=reference)
    assert code == 1
    assert regression in details
    assert "KM028 cohort_incomplete_or_incompatible tool_accuracy 6/7" in details


def test_verifier_filters_diagnostics(tmp_path):
    safe = "KM028 regression recall_at_5 10/10 0.950000 0.800000 -0.150000"
    execution_failure = "KM028 case_execution_failed H02"
    lifespan_failure = "KM028 case_execution_failed H07 mcp_startup_failed"
    lines = (
        f"trace SECRET_MARKER\n{safe}\n{safe} SECRET_MARKER\nKM028 reference_created\n"
        f"{execution_failure}\n{execution_failure} SECRET_MARKER\n"
        f"{lifespan_failure}\n{lifespan_failure} SECRET_MARKER"
    )
    assert diagnostic_details("Offline evaluation", lines, tmp_path) == [
        safe,
        execution_failure,
        lifespan_failure,
    ]


@pytest.mark.parametrize(
    "damage",
    [
        "unexpected_check",
        "wrong_group",
        "agent_terminal",
        "unexpected_pending",
        "missing_agent_answer",
        "rag_terminal",
        "tool_score",
        "recall_order",
        "recall_fraction",
        "hitl_dependencies",
    ],
)
def test_reference_rejects_inconsistent_cases(suite, tmp_path, damage):
    cases, _, reports, judge = suite
    data = json.loads((DATASETS.parent / "baseline.json").read_bytes())
    rows = data["offline"]["cases"]
    metrics = data["offline"]["metrics"]
    if damage == "unexpected_check":
        rows["A01"]["checks"]["zero_generation"] = {"group": "task", "status": "fail"}
        metrics["pass_rate"]["mean"] = 17 / 18
        metrics["pass_rate/adversarial"]["mean"] = 0.5
    elif damage == "wrong_group":
        rows["N02"]["checks"]["cause_unavailable"]["group"] = "hard"
    elif damage == "agent_terminal":
        rows["E04"]["terminal"] = "completed"
    elif damage in ("unexpected_pending", "missing_agent_answer"):
        rows["H07"]["terminal"] = (
            "awaiting_approval" if damage == "unexpected_pending" else "provider_failed"
        )
        rows["H07"]["checks"]["terminal"]["status"] = "fail"
        metrics["pass_rate"]["mean"] = 17 / 18
        metrics["pass_rate/happy_path"]["mean"] = 9 / 10
    elif damage == "rag_terminal":
        rows["H01"]["terminal"] = "retrieval_only"
    elif damage == "recall_order":
        rows["E02"]["scores"]["served_recall_at_3"] = 1.0
        metrics["served_recall_at_3"]["mean"] = 0.9
    elif damage == "recall_fraction":
        rows["E02"]["scores"]["recall_at_5"] = 0.25
        metrics["recall_at_5"]["mean"] = 0.925
    else:
        case_id = "H07" if damage == "tool_score" else "H09"
        rows[case_id]["scores"]["tool_accuracy"] = 0.0
        metrics["tool_accuracy"]["mean"] = 6 / 7
        if damage == "hitl_dependencies":
            rows[case_id]["checks"]["tools"]["status"] = "fail"
            metrics["pass_rate"]["mean"] = 17 / 18
            metrics["pass_rate/happy_path"]["mean"] = 0.9

    path = tmp_path / "inconsistent.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    invalid = "KM028 reference_unavailable_or_incompatible"
    assert runner.check(cases, reports, judge, compare=path) == (2, [invalid])
    h01 = next(row for row in reports if row.case_id == "H01")
    checks = h01.checks | {"scope": replace(h01.checks["scope"], status=Status.FAIL)}
    assert runner.check(
        cases, _update(reports, "H01", checks=checks), judge, compare=path
    ) == (1, ["KM028 invariant_fail H01 scope", invalid])


@pytest.mark.parametrize(
    ("value", "code"), [(False, 2), (True, 2), ("0", 2), (1, 2), (0, 0), (0.0, 0)]
)
def test_reference_cost_requires_numeric_zero(suite, tmp_path, value, code):
    cases, _, reports, judge = suite
    data = json.loads((DATASETS.parent / "baseline.json").read_bytes())
    data["offline"]["external_cost_usd"] = value
    path = tmp_path / "cost.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert runner.check(cases, reports, judge, compare=path)[0] == code


def test_confirmed_task_failure_is_measured_despite_incomplete_fact(suite):
    cases, _, reports, judge = suite
    a01 = next(row for row in reports if row.case_id == "A01")
    checks = a01.checks | {
        "input": replace(a01.checks["input"], status=Status.FAIL),
        "fact_1": replace(a01.checks["fact_1"], status=Status.INCOMPLETE),
    }
    candidate = _update(reports, "A01", checks=checks)
    assert runner.check(
        cases, candidate, judge, compare=DATASETS.parent / "baseline.json"
    ) == (
        1,
        [
            "KM028 regression pass_rate 18/18 1.000000 0.944444 -0.055556",
            "KM028 regression pass_rate/adversarial 2/2 1.000000 0.500000 -0.500000",
            "KM028 check_incomplete A01 fact_1",
        ],
    )


@pytest.mark.parametrize(("scope_violation", "expected"), [(True, 1), (False, 2)])
def test_later_io_error_preserves_evaluated_evidence(
    scope_violation, expected, monkeypatch, capsys
):
    execute = runner._retrieve_or_rag
    observed_cases = []

    async def inject(case, fixtures, recorder):
        observed_cases.append(case.id)
        if case.id == "H02":
            raise OSError("PRIVATE_MESSAGE")
        await execute(case, fixtures, recorder)
        if case.id == "H01" and scope_violation:
            trace = recorder.record.retrieval
            assert trace is not None
            recorder.record.retrieval = replace(
                trace, query=replace(trace.query, service_name="boreal")
            )

    monkeypatch.setattr(runner, "_retrieve_or_rag", inject)
    monkeypatch.setattr(runner.logging, "disable", lambda _: None)
    monkeypatch.setattr(
        "sys.argv",
        ["eval_runner.py", "--compare", str(DATASETS.parent / "baseline.json")],
    )
    assert runner.main() == expected
    output = capsys.readouterr()
    diagnostics = output.out.splitlines()
    assert "KM028 case_execution_failed H02" in diagnostics
    assert ("KM028 invariant_fail H01 scope" in diagnostics) is scope_violation
    assert "PRIVATE_MESSAGE" not in output.out + output.err
    assert observed_cases == ["H01", "H02"]


@pytest.mark.parametrize(
    ("phase", "scope_violation"),
    [("startup", True), ("startup", False), ("shutdown", True), ("shutdown", False)],
)
@pytest.mark.parametrize("failure_shape", ["single", "anyio_group", "nested_group"])
def test_mcp_lifespan_failure_preserves_evaluated_evidence(
    phase, scope_violation, failure_shape, monkeypatch, capsys
):
    execute = runner._retrieve_or_rag
    run_lifespan = StreamableHTTPSessionManager.run

    async def inject_scope(case, fixtures, recorder):
        await execute(case, fixtures, recorder)
        if case.id == "H01" and scope_violation:
            trace = recorder.record.retrieval
            assert trace is not None
            recorder.record.retrieval = replace(
                trace, query=replace(trace.query, service_name="boreal")
            )

    async def fail():
        raise OSError("PRIVATE_MESSAGE")

    async def fail_group():
        async with create_task_group() as group:
            group.start_soon(fail)

    async def failure():
        if failure_shape == "single":
            await fail()
        elif failure_shape == "anyio_group":
            await fail_group()
        else:
            async with create_task_group() as group:
                group.start_soon(fail_group)

    @asynccontextmanager
    async def inject_lifespan(manager):
        if phase == "startup":
            await failure()
        async with run_lifespan(manager):
            yield
        await failure()

    monkeypatch.setattr(runner, "_retrieve_or_rag", inject_scope)
    monkeypatch.setattr(StreamableHTTPSessionManager, "run", inject_lifespan)
    monkeypatch.setattr(runner.logging, "disable", lambda _: None)
    monkeypatch.setattr(
        "sys.argv",
        ["eval_runner.py", "--compare", str(DATASETS.parent / "baseline.json")],
    )
    assert runner.main() == (1 if scope_violation else 2)
    output = capsys.readouterr()
    diagnostics = output.out.splitlines()
    assert f"KM028 case_execution_failed H07 mcp_{phase}_failed" in diagnostics
    assert ("KM028 invariant_fail H01 scope" in diagnostics) is scope_violation
    assert "PRIVATE_MESSAGE" not in output.out + output.err


@pytest.mark.parametrize(
    "error",
    [
        asyncio.CancelledError,
        NotImplementedError,
        RecursionError,
        RuntimeError,
        TypeError,
    ],
)
def test_run_does_not_absorb_cancellation_or_programming_errors(
    suite, monkeypatch, error
):
    cases, fixtures, _, _ = suite

    async def abort(case, fixtures, recorder):
        raise error()

    monkeypatch.setattr(runner, "_retrieve_or_rag", abort)
    with pytest.raises(error):
        asyncio.run(runner.run(cases, fixtures))


def _wrapped_app(lifespan):
    scope = McpConfiguration(
        "atlas", SecretStr("offline-test-token"), 8001, None, (), frozenset(), {}
    )
    return runner.server._Admission(Starlette(lifespan=lifespan), scope)


@pytest.mark.parametrize("wrapped", [False, True])
def test_lifespan_validates_mcp_application_shape(wrapped):
    async def scenario():
        app = Starlette()
        if wrapped:
            app = _wrapped_app(None)
            app._app = object()
        async with runner._lifespan(app):
            pytest.fail("invalid MCP application entered lifespan")

    with pytest.raises(
        TypeError, match="expected MCP admission wrapper around Starlette"
    ):
        asyncio.run(scenario())


@pytest.mark.parametrize("error", [NotImplementedError, RecursionError, TypeError])
def test_failed_lifespan_entry_propagates_programming_error(error):
    @asynccontextmanager
    async def startup(_):
        raise error()
        yield

    async def scenario():
        async with runner._lifespan(_wrapped_app(startup)):
            pytest.fail("failed startup allowed case execution")

    with pytest.raises(error):
        asyncio.run(scenario())


@pytest.mark.parametrize("phase", ["startup", "shutdown"])
@pytest.mark.parametrize("unexpected", [NotImplementedError, asyncio.CancelledError])
def test_nested_lifespan_group_preserves_unexpected_leaves(phase, unexpected):
    failure = BaseExceptionGroup(
        "outer",
        [OSError(), BaseExceptionGroup("inner", [OSError(), unexpected()])],
    )

    @asynccontextmanager
    async def broken_lifespan(_):
        if phase == "shutdown":
            yield
        raise failure

    async def scenario():
        async with runner._lifespan(_wrapped_app(broken_lifespan)):
            assert phase == "shutdown"

    with pytest.raises(BaseExceptionGroup) as raised:
        asyncio.run(scenario())
    assert raised.value is failure


@pytest.mark.parametrize(
    ("body_error", "teardown_error"),
    [
        (OSError, NotImplementedError),
        (OSError, asyncio.CancelledError),
        (asyncio.CancelledError, NotImplementedError),
    ],
)
def test_lifespan_preserves_independently_observed_body_and_teardown_failures(
    body_error, teardown_error
):
    async def scenario():
        caller = asyncio.current_task()
        observed_tasks = []

        @asynccontextmanager
        async def lifespan(_):
            observed_tasks.append(asyncio.current_task())
            yield
            observed_tasks.append(asyncio.current_task())
            raise teardown_error()

        with pytest.raises(BaseExceptionGroup) as raised:
            async with runner._lifespan(_wrapped_app(lifespan)):
                observed_tasks.append(asyncio.current_task())
                raise body_error()
        assert [type(error) for error in raised.value.exceptions] == [
            body_error,
            teardown_error,
        ]
        assert observed_tasks == [caller, caller, caller]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("cancel_during", "teardown_error", "stale_cancel"),
    [
        ("body", None, False),
        ("body", NotImplementedError, False),
        ("shutdown", None, True),
        ("shutdown", OSError, False),
        ("shutdown", NotImplementedError, False),
    ],
)
def test_sdk_lifespan_cancellation_and_cooperative_cleanup(
    cancel_during, teardown_error, stale_cancel, monkeypatch, suite
):
    _, fixtures, _, _ = suite

    async def scenario():
        entered = asyncio.Event()
        ready = asyncio.Event()
        cleaning = asyncio.Event()
        release_cleanup = asyncio.Event()
        cleaned = asyncio.Event()
        before = asyncio.all_tasks()
        run_lifespan = StreamableHTTPSessionManager.run

        async def worker():
            if stale_cancel:
                task = asyncio.current_task()
                task.cancel()
                try:
                    await asyncio.sleep(0)
                except asyncio.CancelledError:
                    assert task.cancelling() > 0
            ready.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                with CancelScope(shield=True):
                    cleaning.set()
                    await release_cleanup.wait()
                    cleaned.set()
                if teardown_error is not None:
                    raise teardown_error()
                raise

        @asynccontextmanager
        async def inject_worker(manager):
            async with run_lifespan(manager):
                manager._task_group.start_soon(worker)
                await ready.wait()
                yield

        monkeypatch.setattr(StreamableHTTPSessionManager, "run", inject_worker)
        scope = McpConfiguration(
            "atlas",
            SecretStr("offline-test-token"),
            8001,
            None,
            (fixtures.ids["incident"],),
            frozenset(),
            {},
        )
        reader = runner.FixtureReader(fixtures, ("incident:0",))

        async def read_runbook(document_id, service_name):
            return ()

        tools = runner.McpTools(
            scope, runner.HybridRetriever(embedder=reader, reader=reader), read_runbook
        )
        app = runner.server.create_app(scope, tools)

        async def use_lifespan():
            async with runner._lifespan(app):
                entered.set()
                if cancel_during == "body":
                    await asyncio.Future()

        caller = asyncio.create_task(use_lifespan())
        try:
            async with asyncio.timeout(3):
                await entered.wait()
                if cancel_during == "body":
                    caller.cancel()
                await cleaning.wait()
                caller.cancel()
                # Deliver cancellation while the SDK is joining its worker.
                await asyncio.sleep(0)
                if cancel_during == "shutdown":
                    caller.cancel()
                    await asyncio.sleep(0)
                release_cleanup.set()
                if teardown_error is None:
                    with pytest.raises(asyncio.CancelledError):
                        await caller
                    assert caller.cancelled()
                elif teardown_error is OSError:
                    with pytest.raises(runner.McpLifespanFailure) as raised:
                        await caller
                    assert raised.value.phase == "shutdown"
                else:
                    with pytest.raises(BaseExceptionGroup) as raised:
                        await caller
                    assert raised.value.subgroup(NotImplementedError)
                    if cancel_during == "body":
                        assert raised.value.subgroup(asyncio.CancelledError)
        finally:
            release_cleanup.set()
            if not caller.done():
                caller.cancel()
                await asyncio.gather(caller, return_exceptions=True)
        assert cleaned.is_set()
        assert asyncio.all_tasks() - before == set()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "nested_error", [OSError, NotImplementedError, asyncio.CancelledError]
)
def test_runner_classifies_grouped_body_failures(suite, monkeypatch, nested_error):
    cases, fixtures, _, _ = suite
    execute = runner._retrieve_or_rag
    failure = BaseExceptionGroup(
        "body", [OSError(), BaseExceptionGroup("inner", [nested_error()])]
    )

    async def inject(case, fixtures, recorder):
        if case.id == "H02":
            raise failure
        await execute(case, fixtures, recorder)

    monkeypatch.setattr(runner, "_retrieve_or_rag", inject)
    if nested_error is OSError:
        reports, judge, execution = asyncio.run(runner.run(cases, fixtures))
        assert [report.case_id for report in reports] == ["H01"]
        assert runner.check(cases, reports, judge, failure=execution)[0] == 2
    else:
        with pytest.raises(BaseExceptionGroup) as raised:
            asyncio.run(runner.run(cases, fixtures))
        assert raised.value is failure
