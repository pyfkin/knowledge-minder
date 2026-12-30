import asyncio
import json
import logging
from uuid import UUID

import httpx2
import pytest

from app.adapters.ollama import FEEDBACK, make_llm_http_client
from app.adapters.request_execution import RequestExecutionController, RequestPolicy
from app.core.config import LLMSettings
from app.database import documents
from app.domain.grounded_answers import (
    AnswerDeadlineExceeded,
    AnswerInputInvalid,
    AnswerInputTooLarge,
    DocumentExcerpt,
    PrimarySourceNotFound,
    ProviderBudgetExceeded,
    ProviderRequestFailed,
    SourceOffer,
    SourceRetrievalFailed,
    ToolPolicyViolation,
)
from app.services import grounded_answers as service

pytestmark = pytest.mark.usefixtures("synthetic_provider")

PRIMARY, SECOND, THIRD, ABSENT = (UUID(int=i) for i in range(10, 14))
QUESTION = "Synthetic private question?"
TOOL = "get_source_excerpt"
ARGS = f' {{ "document_id": "{str(SECOND).upper()}" }} '
CALL_ID = "é" * 64


def plan(name: str = TOOL, args: str = ARGS) -> dict:
    return {
        "tool_calls": [
            {
                "id": CALL_ID,
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        ]
    }


def answer(*ids: UUID) -> dict:
    return {
        "content": json.dumps(
            {
                "status": "answered",
                "text": "Synthetic answer",
                "reasoning": "Synthetic explanation",
                "missing_information": [],
                "cited_document_ids": list(map(str, ids)),
            }
        )
    }


class Workflow:
    def __init__(self, patch: pytest.MonkeyPatch):
        self.texts = {PRIMARY: "Primary secret", SECOND: "Additional secret"}
        self.titles = {SECOND: "Calendar secret", THIRD: "Notes"}
        self.reads: list[tuple[UUID, int]] = []
        self.lookups: list[tuple[UUID, ...]] = []
        self.requests: list[dict] = []
        self.sizes: list[int] = []
        self.responses: list[dict | int] = []
        self.progress: list[service.Progress] = []
        self.clients: list[httpx2.AsyncClient] = []
        self.timeout = 180
        patch.setattr(service, "select_document_excerpt", self.read)
        patch.setattr(service, "select_source_offers", self.offers)
        patch.setattr(
            service, "load_llm_settings", lambda: LLMSettings.model_construct()
        )
        patch.setattr(service, "make_llm_http_client", self.client)
        patch.setattr(
            service,
            "RequestPolicy",
            lambda *args, **kwargs: RequestPolicy(
                timeout_seconds=self.timeout, transport_backoffs=(0, 0)
            ),
        )

    async def read(self, document_id: UUID, limit: int) -> DocumentExcerpt | None:
        self.reads.append((document_id, limit))
        if document_id != PRIMARY:
            assert self.requests and "tools" in self.requests[-1]
        if document_id in self.texts:
            return DocumentExcerpt(document_id, self.texts[document_id][:limit])
        return None

    async def offers(self, ids: tuple[UUID, ...]) -> tuple[SourceOffer, ...]:
        self.lookups.append(ids)
        return tuple(
            SourceOffer(i, self.titles[i][:128])
            for i in reversed(ids)
            if i in self.titles
        )

    def client(self, settings: LLMSettings) -> httpx2.AsyncClient:
        def handle(request: httpx2.Request) -> httpx2.Response:
            self.sizes.append(len(request.content))
            assert self.sizes[-1] <= settings.max_request_bytes
            self.requests.append(json.loads(request.content))
            response = self.responses.pop(0)
            if isinstance(response, int):
                return httpx2.Response(response)
            choice = {
                "finish_reason": "tool_calls" if "tool_calls" in response else "stop",
                "message": {"role": "assistant", **response},
            }
            return httpx2.Response(
                200,
                json={
                    "choices": [choice],
                    "usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 10,
                        "total_tokens": 12,
                    },
                },
            )

        client = make_llm_http_client(settings, transport=httpx2.MockTransport(handle))
        self.clients.append(client)
        return client

    async def report(self, value: service.Progress) -> None:
        self.progress.append(value)

    def run(
        self,
        *responses: dict | int,
        ids: tuple[UUID, ...] = (SECOND,),
        question: str = QUESTION,
    ):
        self.responses = list(responses)
        return asyncio.run(
            service.answer_question(
                question=question,
                primary_document_id=PRIMARY,
                additional_document_ids=ids,
                on_progress=self.report,
            )
        )


@pytest.fixture
def flow(monkeypatch: pytest.MonkeyPatch) -> Workflow:
    return Workflow(monkeypatch)


@pytest.mark.parametrize("ids", [(), (PRIMARY,), (ABSENT,)])
def test_direct_generation(
    flow: Workflow, ids: tuple[UUID, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    def controller(policy, **options):
        return RequestExecutionController(policy, **(options | {"output_limit": 3072}))

    # Keep the legacy four-send ordering observable under a sufficient policy.
    monkeypatch.setattr(service, "RequestExecutionController", controller)
    flow.run(500, {"content": "invalid"}, 503, answer(PRIMARY), ids=ids)
    assert flow.progress == ["preparing", "generating"]
    assert flow.lookups == ([ids] if ABSENT in ids else [])
    assert flow.reads == [(PRIMARY, 1024)]
    assert len(flow.requests) == 4
    assert all("tools" not in request for request in flow.requests)


def test_default_budget_can_end_retry_and_repair_before_attempt_capacity(
    flow: Workflow,
) -> None:
    with pytest.raises(ProviderBudgetExceeded, match="output_budget_exhausted"):
        flow.run(500, {"content": "invalid"}, 503, answer(PRIMARY), ids=())
    assert [request["max_tokens"] for request in flow.requests] == [768, 768, 758]
    assert len(flow.responses) == 1


def test_missing_primary(flow: Workflow) -> None:
    del flow.texts[PRIMARY]
    with pytest.raises(PrimarySourceNotFound):
        flow.run()
    assert flow.reads == [(PRIMARY, 1024)]
    assert not flow.lookups and not flow.requests


def test_reject_before_retrieval(flow: Workflow) -> None:
    with pytest.raises(AnswerInputTooLarge):
        flow.run(ids=(PRIMARY,) * 6)
    with pytest.raises(AnswerInputTooLarge):
        flow.run(question="é" * 193)
    with pytest.raises(AnswerInputInvalid):
        flow.run(question=" ")
    assert not flow.reads and not flow.lookups and not flow.requests


def test_no_call_discards_prose_and_restores_order(flow: Workflow) -> None:
    flow.titles[THIRD] = "界" * 60
    flow.run(
        {"content": "unused prose"},
        answer(PRIMARY),
        ids=(PRIMARY, THIRD, SECOND, THIRD, ABSENT),
    )
    assert flow.lookups == [(THIRD, SECOND, ABSENT)]
    assert flow.reads == [(PRIMARY, 1024)]
    planning, final = flow.requests
    assert "reasoning_effort" not in planning
    assert planning["max_tokens"] == 128 and planning["tool_choice"] == "auto"
    (tool,) = planning["tools"]
    assert tool["function"]["name"] == TOOL
    assert json.loads(planning["messages"][1]["content"])["offers"] == [
        {"document_id": str(THIRD), "title": "界" * 42},
        {"document_id": str(SECOND), "title": flow.titles[SECOND]},
    ]
    assert len(final["messages"]) == 2 and "unused prose" not in str(final)


def test_correlated_retry_and_shared_attempts(
    flow: Workflow, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    result = flow.run(
        500, plan(), answer(THIRD), 503, answer(SECOND), ids=(SECOND, THIRD)
    )
    assert flow.progress == [
        "preparing",
        "planning",
        "tool_started",
        "success",
        "generating",
    ]
    assert result.cited_document_ids == (SECOND,)
    assert flow.reads == [(PRIMARY, 1024), (SECOND, 512)]
    assert flow.lookups == [(SECOND, THIRD)]
    first, planning, final, retry, last = flow.requests
    assert first == planning
    assert last == retry | {"max_tokens": 748}
    for request in (final, retry):
        assert request["max_tokens"] == 768
        assert "tools" not in request and "tool_choice" not in request
    system, user, assistant, tool = final["messages"]
    assert json.loads(user["content"]) == {
        "question": QUESTION,
        "excerpts": [{"document_id": str(PRIMARY), "text": flow.texts[PRIMARY]}],
    }
    assert assistant == {"role": "assistant", **plan()}
    assert tool["role"] == "tool" and tool["tool_call_id"] == CALL_ID
    assert json.loads(tool["content"]) == {
        "document_id": str(SECOND),
        "text": flow.texts[SECOND],
    }
    assert retry["messages"][0] == system
    assert retry["messages"][2:] == final["messages"][2:]
    assert json.loads(retry["messages"][1]["content"]) == (
        json.loads(user["content"])
        | {"validation_feedback": FEEDBACK["invalid_citations"]}
    )
    for private in (QUESTION, CALL_ID, ARGS, *flow.texts.values(), flow.titles[SECOND]):
        assert private not in caplog.text
    assert "phase=planning" in caplog.text and "phase=final" in caplog.text


@pytest.mark.parametrize(
    ("name", "args", "code"),
    [
        ("other", ARGS, "unknown_tool"),
        (TOOL, "{", "invalid_arguments"),
        (TOOL, json.dumps({"document_id": str(THIRD)}), "source_not_allowed"),
        (TOOL, ARGS, "source_unavailable"),
    ],
)
def test_error_continuation(flow: Workflow, name: str, args: str, code: str) -> None:
    del flow.texts[SECOND]
    proposal = plan(name, args)
    flow.run(proposal, answer(SECOND), answer(PRIMARY))
    steps = ["tool_started", "unavailable"] if code == "source_unavailable" else []
    assert flow.progress == ["preparing", "planning", *steps, "generating"]
    assert flow.reads == [(PRIMARY, 1024)] + (
        [(SECOND, 512)] if code == "source_unavailable" else []
    )
    assert flow.lookups == [(SECOND,)]
    _, final, retry = flow.requests
    assert final["messages"][0] == retry["messages"][0]
    assert final["messages"][2:] == retry["messages"][2:]
    assert json.loads(retry["messages"][1]["content"]) == (
        json.loads(final["messages"][1]["content"])
        | {"validation_feedback": FEEDBACK["invalid_citations"]}
    )
    _, _, assistant, tool = final["messages"]
    assert assistant == {"role": "assistant", **proposal}
    assert tool["tool_call_id"] == CALL_ID and json.loads(tool["content"]) == {
        "error": code
    }


def test_transport_retries_do_not_reset(flow: Workflow) -> None:
    with pytest.raises(ProviderRequestFailed, match="transport_retries_exhausted"):
        flow.run(503, 500, plan(), 503)
    assert len(flow.requests) == 4


def test_second_call_during_retry_is_terminal(flow: Workflow) -> None:
    with pytest.raises(ToolPolicyViolation):
        flow.run(plan(), answer(), plan())
    assert flow.reads == [(PRIMARY, 1024), (SECOND, 512)]
    assert len(flow.requests) == 3


def test_largest_retry_exact_fit_with_escaping(flow: Workflow) -> None:
    flow.texts[PRIMARY] = "界" * 400
    flow.texts[SECOND] = '"' * 30 + "a" * 512
    flow.run(plan(), answer(), answer(SECOND))
    planning, final, retry = flow.requests
    for request in (planning, final, retry):
        assert (
            json.loads(request["messages"][1]["content"])["excerpts"][0]["text"]
            == "界" * 341
        )
    assert retry["messages"][0] == final["messages"][0]
    assert json.loads(retry["messages"][1]["content"])["validation_feedback"] == max(
        FEEDBACK.values(), key=len
    )
    selected = json.loads(retry["messages"][-1]["content"])["text"]
    assert (
        flow.texts[SECOND].startswith(selected)
        and selected.endswith("a")
        and len(selected) < 512
    )
    assert flow.sizes[-1] == 3584


@pytest.mark.parametrize("name", [TOOL, "unknown"])
def test_indispensable_history_overflow(flow: Workflow, name: str) -> None:
    with pytest.raises(AnswerInputTooLarge):
        flow.run(plan(name, ARGS + " " * 3500))
    assert len(flow.requests) == 1


@pytest.mark.parametrize("external", [False, True])
def test_retrieval_in_active_deadline(
    flow: Workflow, monkeypatch: pytest.MonkeyPatch, external: bool
) -> None:
    entered = asyncio.Event()

    async def wait(*args: object) -> None:
        entered.set()
        await asyncio.Event().wait()

    async def exercise() -> None:
        task = asyncio.create_task(
            service.answer_question(question=QUESTION, primary_document_id=PRIMARY)
        )
        if external:
            await asyncio.wait_for(entered.wait(), timeout=2)
            task.cancel()
        with pytest.raises(
            asyncio.CancelledError if external else AnswerDeadlineExceeded
        ):
            await asyncio.wait_for(task, timeout=2)

    if not external:
        flow.timeout = 1
    monkeypatch.setattr(service, "select_document_excerpt", wait)
    asyncio.run(exercise())
    assert entered.is_set() and not flow.requests


@pytest.mark.parametrize("constrained_by_planning", [True, False])
def test_longest_primary_prefix_for_both_requests(
    flow: Workflow, constrained_by_planning: bool
) -> None:
    flow.texts[PRIMARY] = '"' * 400 + "a" * 624
    ids = tuple(UUID(int=i) for i in range(20, 25))
    flow.titles = dict.fromkeys(ids, '"' * 70 if constrained_by_planning else "A")
    flow.run({"content": "no call"}, answer(), answer(PRIMARY), ids=ids)
    planning, final, retry = flow.requests
    selected = json.loads(planning["messages"][1]["content"])["excerpts"]
    assert flow.texts[PRIMARY].startswith(selected[0]["text"])
    assert len(selected[0]["text"]) < 1024
    for request in (final, retry):
        assert json.loads(request["messages"][1]["content"])["excerpts"] == selected
    step = 4 if selected[0]["text"].endswith('"') else 1
    assert 3584 - flow.sizes[0 if constrained_by_planning else -1] < step


def test_blank_required_excerpt(flow: Workflow) -> None:
    flow.texts[PRIMARY] = " " * 1024 + "hidden"
    with pytest.raises(AnswerInputInvalid):
        flow.run(ids=())
    assert not flow.requests


def test_multiple_calls_never_execute(flow: Workflow) -> None:
    proposal = plan()
    proposal["tool_calls"] *= 2
    with pytest.raises(ToolPolicyViolation):
        flow.run(proposal)
    assert flow.reads == [(PRIMARY, 1024)]
    assert len(flow.requests) == 1


@pytest.mark.parametrize("stage", ["connect", "query", "close"])
def test_safe_database_failure(
    flow: Workflow,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import traceback

    from pydantic import SecretStr

    from app.core.config import DatabaseSettings

    marker = "synthetic-private-database-detail"

    class Connection:
        async def fetchrow(self, *args: object) -> None:
            if stage == "query":
                raise OSError(marker)

        async def close(self, **kwargs: object) -> None:
            if stage == "close":
                raise OSError(marker)

    async def connect(**kwargs: object) -> Connection:
        if stage == "connect":
            raise OSError(marker)
        return Connection()

    settings = DatabaseSettings.model_construct(
        db="synthetic", user="synthetic", password=SecretStr(marker)
    )
    monkeypatch.setattr(documents, "DatabaseSettings", lambda: settings)
    monkeypatch.setattr(documents.asyncpg, "connect", connect)
    monkeypatch.setattr(
        service, "select_document_excerpt", documents.select_document_excerpt
    )
    with pytest.raises(SourceRetrievalFailed) as caught:
        flow.run()
    assert marker not in "".join(traceback.format_exception(caught.value)) + caplog.text
    assert not flow.requests


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        (" " * 127 + "A", " " * 127 + "A"),
        (" " * 128 + "A", " " * 128),
        (" " * 127 + "éA", " " * 127),
        ("é" + " " * 125 + "界A", "é" + " " * 125),
    ],
)
def test_metadata_prefix(flow: Workflow, title: str, expected: str) -> None:
    flow.titles[SECOND] = title
    result = flow.run({"content": "no call"}, answer(PRIMARY))
    assert result.cited_document_ids == (PRIMARY,)
    planning, _ = flow.requests
    (offer,) = json.loads(planning["messages"][1]["content"])["offers"]
    assert offer == {"document_id": str(SECOND), "title": expected}
