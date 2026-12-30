import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import UUID

import pytest

from app.adapters.admission import (
    Charge,
    ProviderSession,
    checked_usage,
    current_provider_session,
    estimate_chat_input,
    production_session,
    use_provider_session,
)
from app.core.config import EmbeddingSettings, TraceSettings
from app.domain.grounded_answers import ProviderBudgetExceeded
from app.domain.retrieval import ACTIVE_PROFILE, SearchQuery
from app.mcp_server import __main__ as mcp_composition

ROUTE = ("http://127.0.0.1:11434/v1", "synthetic-model", "rag_final")


def test_unconfigured_session_refuses_estimation_and_pricing() -> None:
    session = ProviderSession()
    with pytest.raises(ProviderBudgetExceeded, match="input_estimate_unavailable"):
        session.input_for(ROUTE, b"{}")
    with pytest.raises(ProviderBudgetExceeded, match="unpriced_provider"):
        session.cost_for(ROUTE, b"{}", local=True)

    approved_local = ProviderSession(local_no_billing=True)
    assert approved_local.cost_for(ROUTE, b"{}", local=True) == 0
    with pytest.raises(ProviderBudgetExceeded, match="unpriced_provider"):
        approved_local.cost_for(ROUTE, b"{}", local=False)

    explicit = ProviderSession(
        input_estimate=lambda endpoint, model, body: (
            6 if (endpoint, model, body) == (*ROUTE[:2], b"{}") else None
        )
    )
    assert current_provider_session() is None
    with use_provider_session(explicit):
        assert current_provider_session() is explicit
        assert explicit.input_for(ROUTE, b"{}") == 6
        with pytest.raises(ProviderBudgetExceeded, match="input_estimate_unavailable"):
            explicit.input_for(ROUTE, b'{"changed":true}')
    assert current_provider_session() is None


def test_production_session_estimates_the_complete_utf8_body(monkeypatch) -> None:
    monkeypatch.setenv("BUDGET_MAX_INPUT_TOKENS", "1000")
    session = production_session(TraceSettings.model_construct(local_no_billing=True))
    body = (
        '{"model":"qwen3:4b-instruct","messages":[{"role":"system","content":"café"},'
        '{"role":"tool","content":"証拠"}],"tools":[{}],"response_format":{"type":"json_schema"}}'
    ).encode()
    estimate = (len(body) + 2) // 3 + 128
    assert session.input_for(ROUTE, body) == estimate
    assert estimate_chat_input(ROUTE[0], ROUTE[1], body[:-3]) == estimate - 1


def test_mcp_embedding_rejects_unverified_billing_before_client_creation(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        mcp_composition,
        "load_embedding_settings",
        lambda: EmbeddingSettings.model_construct(),
    )
    monkeypatch.setattr(
        mcp_composition,
        "load_trace_settings",
        lambda: TraceSettings.model_construct(local_no_billing=False),
    )
    monkeypatch.setattr(
        mcp_composition,
        "make_embedding_http_client",
        lambda *_args, **_kwargs: pytest.fail(
            "unpriced retrieval opened a provider client"
        ),
    )
    query = SearchQuery(
        "synthetic", "guides", (UUID(int=1),), ACTIVE_PROFILE.profile_hash
    )
    with pytest.raises(ProviderBudgetExceeded, match="unpriced_provider"):
        asyncio.run(mcp_composition._IncidentRetriever().retrieve(query=query))


@pytest.mark.parametrize(
    ("limit", "reservation"),
    [
        (Charge(3, 10, 10), Charge(2, 1, 1)),
        (Charge(10, 3, 10), Charge(1, 2, 1)),
        (Charge(10, 10, 3), Charge(1, 1, 2)),
    ],
)
def test_competing_workflows_cannot_spend_the_same_allowance(
    limit: Charge, reservation: Charge
) -> None:
    session = ProviderSession(
        rolling_input_tokens=limit.input,
        rolling_output_tokens=limit.output,
        rolling_cost=limit.cost,
    )
    ready = Barrier(2)

    def admit() -> bool:
        # Both workflows observe enough allowance before either one reserves.
        assert session.availability() == limit
        ready.wait(timeout=5)
        try:
            session.reserve(reservation)
        except ProviderBudgetExceeded as error:
            assert str(error) == "rolling_budget_exhausted"
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as workers:
        attempts = [workers.submit(admit) for _ in range(2)]
        assert sorted(future.result(timeout=6) for future in attempts) == [False, True]
    assert session.availability() == limit - reservation


def test_rolling_settlement_releases_only_proven_unused_amounts() -> None:
    now = 100.0
    session = ProviderSession(
        rolling_input_tokens=15,
        rolling_output_tokens=24,
        rolling_cost=14,
        window_seconds=10,
        capacity=2,
        clock=lambda: now,
    )
    limits = Charge(15, 24, 14)
    unknown = session.reserve(Charge(6, 8, 4))
    never_sent = session.reserve(Charge(2, 3, 2))
    with pytest.raises(ProviderBudgetExceeded):
        session.reserve(Charge())
    session.settle(never_sent, Charge(), unsent=True)
    assert session.availability() == limits - unknown.charge
    known_output = Charge(6, 2, 4)
    session.settle(unknown, known_output)
    session.settle(unknown, Charge())
    assert session.availability() == limits - known_output
    now += 10
    assert session.availability() == limits
    assert not unknown.in_window


def test_actual_growth_blocks_another_reserved_send_before_transport() -> None:
    session = ProviderSession(rolling_input_tokens=6)
    observed = Barrier(2)
    settled = Barrier(2)
    first = session.reserve(Charge(input=3))

    def competing_workflow() -> None:
        second = session.reserve(Charge(input=3))
        observed.wait(timeout=5)
        settled.wait(timeout=5)
        with pytest.raises(ProviderBudgetExceeded, match="rolling_budget_exhausted"):
            session.confirm_send(second)
        session.settle(second, Charge(), unsent=True)

    with ThreadPoolExecutor(max_workers=1) as workers:
        future = workers.submit(competing_workflow)
        observed.wait(timeout=5)
        session.settle(first, Charge(input=6))
        settled.wait(timeout=5)
        future.result(timeout=6)
    assert session.availability().input == 0


def test_breaker_holds_one_probe_and_ignores_stale_completions() -> None:
    now = 15.0
    session = ProviderSession(clock=lambda: now)

    def complete(outcome):
        lease = session.enter_route(ROUTE)
        assert lease is not None
        session.finish_route(lease, outcome)

    stale = session.enter_route(ROUTE)
    assert stale is not None
    complete("transient")
    complete("transient")
    complete("terminal")
    for _ in range(3):
        complete("transient")
    assert not session.available_route(ROUTE)
    session.finish_route(stale, "usable")
    assert session.enter_route(ROUTE) is None
    now += 30
    probe = session.enter_route(ROUTE)
    assert probe is not None and probe.probe
    assert session.enter_route(ROUTE) is None
    session.finish_route(probe, "unsent")
    complete("interrupted")
    assert session.enter_route(ROUTE) is None
    now += 30
    complete("usable")
    ordinary = session.enter_route(ROUTE)
    assert ordinary is not None and not ordinary.probe
    session.disable_route(ordinary)
    session.finish_route(ordinary, "usable")
    now += 3600
    assert session.enter_route(ROUTE) is None
    assert ProviderSession().available_route(ROUTE)


@pytest.mark.parametrize(
    ("usage", "counts"),
    [
        ({"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}, (2, 3)),
        ({"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 4}, (None, None)),
        ({"prompt_tokens": True, "completion_tokens": 3}, (None, 3)),
        ({"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 4}, (None, None)),
        ({"prompt_tokens": 2, "total_tokens": False}, (None, None)),
        ({"completion_tokens": 1}, (None, 1)),
    ],
)
def test_usage_bounds_only_settle_attributable_counts(
    usage: dict[str, object], counts: tuple[int | None, int | None]
) -> None:
    assert checked_usage({"usage": usage}) == counts
