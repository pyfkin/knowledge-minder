import asyncio
import errno
import json
import logging
from dataclasses import replace
from typing import Literal
from uuid import UUID

import httpx2
import pytest
from pydantic import SecretStr

from app.adapters.admission import (
    ProviderSession,
    estimate_chat_input,
    use_provider_session,
)
from app.adapters.ollama import (
    FEEDBACK,
    GroundedAnswerWire,
    OllamaGroundedAnswerGenerator,
    OllamaGroundedSourcePlanner,
    OllamaRagAnswerGenerator,
    make_llm_http_client,
)
from app.adapters.request_execution import RequestExecutionController, RequestPolicy
from app.core.config import LLMSettings, TraceSettings
from app.core.telemetry import Telemetry, span
from app.domain.grounded_answers import (
    AnswerDeadlineExceeded,
    AnswerInputInvalid,
    AnswerInputTooLarge,
    AnswerRefused,
    AnswerTruncated,
    AnswerValidationExhausted,
    DocumentExcerpt,
    GroundedAnswerContext,
    GroundedAnswerError,
    ProviderBudgetExceeded,
    ProviderProtocolError,
    ProviderRequestFailed,
    SourceOffer,
    SourcePlanningContext,
    ToolCallProposal,
    ToolExchange,
    ToolPolicyViolation,
    ValidationReason,
)
from app.domain.rag_answers import RagContext

pytestmark = pytest.mark.usefixtures("synthetic_provider")

ID = UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
CONTEXT = GroundedAnswerContext(
    "Synthetic question?", (DocumentExcerpt(ID, 'Synthetic "evidence" café.'),)
)
DRAFT = {
    "status": "answered",
    "text": " Yes. ",
    "cited_document_ids": [str(ID).upper()],
    "reasoning": "Supported by the excerpt.",
    "missing_information": [],
}


def completion(
    content: object = json.dumps(DRAFT),
    *,
    finish: str = "stop",
    usage: dict | None = None,
    **message: object,
) -> dict:
    return {
        "choices": [
            {
                "finish_reason": finish,
                "message": {"role": "assistant", "content": content, **message},
            }
        ],
        "usage": usage,
    }


async def record_delay(_delay: float) -> None:
    pass


class Workflow:
    def __init__(
        self,
        *,
        settings: LLMSettings | None = None,
        policy: RequestPolicy | None = None,
        cap: Literal[4, 5] = 4,
    ) -> None:
        self.settings = settings or LLMSettings(_env_file=None)
        self.execution = RequestExecutionController(
            policy or RequestPolicy(timeout_seconds=self.settings.timeout_seconds),
            max_attempts=cap,
            sleep=record_delay,
        )
        self.requests: list[httpx2.Request] = []

    async def run(
        self,
        *responses: httpx2.Response | httpx2.RequestError,
        context: GroundedAnswerContext = CONTEXT,
        planning: bool = False,
    ):
        def handle(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(request)
            outcome = responses[len(self.requests) - 1]
            if isinstance(outcome, httpx2.RequestError):
                raise outcome
            return outcome

        async with make_llm_http_client(
            self.settings, transport=httpx2.MockTransport(handle)
        ) as client:
            self.client = client
            generator = OllamaGroundedAnswerGenerator(
                settings=self.settings, client=client, execution=self.execution
            )

            async def operation():
                if planning:
                    self.execution.reserve_attempt()
                    await client.post("chat/completions")
                return await generator.generate(context=context)

            return await self.execution.run(operation)


@pytest.mark.parametrize("with_key", [False, True])
def test_exact_http_contract_and_uuid_normalization(with_key: bool) -> None:
    settings = LLMSettings(
        _env_file=None, api_key=SecretStr("synthetic-key") if with_key else None
    )
    workflow = Workflow(settings=settings)
    result = asyncio.run(workflow.run(httpx2.Response(200, json=completion())))
    assert result.cited_document_ids == (ID,)
    assert result.text == " Yes. "
    (request,) = workflow.requests
    assert request.method == "POST"
    assert str(request.url) == "http://127.0.0.1:11434/v1/chat/completions"
    assert request.headers.get("authorization") == (
        "Bearer synthetic-key" if with_key else None
    )
    assert request.headers["accept-encoding"] == "identity"
    assert request.headers["content-type"] == "application/json"
    body = json.loads(request.content)
    assert (
        request.content
        == json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode()
    )
    assert set(body) == {
        "model",
        "messages",
        "stream",
        "temperature",
        "max_tokens",
        "response_format",
    }
    assert body["model"] == settings.model
    assert body["stream"] is False
    assert type(body["temperature"]) is int and body["temperature"] == 0
    assert body["max_tokens"] == 768
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "grounded_answer",
            "strict": True,
            "schema": GroundedAnswerWire.model_json_schema(),
        },
    }
    assert body["response_format"]["json_schema"]["strict"] is True
    instructions, data = body["messages"]
    assert instructions["role"] == "system"
    assert CONTEXT.question not in instructions["content"]
    assert data["role"] == "user"
    assert json.loads(data["content"]) == {
        "question": CONTEXT.question,
        "excerpts": [{"document_id": str(ID), "text": CONTEXT.excerpts[0].text}],
    }
    assert workflow.execution.attempts == 1
    assert workflow.client.is_closed


def test_insufficient_evidence() -> None:
    content = json.dumps(
        dict(
            DRAFT,
            status="insufficient_evidence",
            cited_document_ids=[],
            missing_information=["Release date"],
        )
    )
    result = asyncio.run(Workflow().run(httpx2.Response(200, json=completion(content))))
    assert result.status == "insufficient_evidence"
    assert result.missing_information == ("Release date",)


def test_mock_transport_does_not_supply_an_estimator() -> None:
    with use_provider_session(
        ProviderSession(
            local_no_billing=True,
            max_input_tokens=4096,
            rolling_input_tokens=4096,
            rolling_output_tokens=4096,
        )
    ):
        workflow = Workflow()
        with pytest.raises(ProviderBudgetExceeded, match="input_estimate_unavailable"):
            asyncio.run(workflow.run())
    assert workflow.execution.attempts == 0
    assert not workflow.requests
    assert workflow.client.is_closed


def test_estimated_input_admission_matches_actual_request_bytes() -> None:
    probe = Workflow()
    asyncio.run(probe.run(httpx2.Response(200, json=completion())))
    (request,) = probe.requests
    estimate = (len(request.content) + 2) // 3 + 128
    for limit in (estimate - 1, estimate):
        session = ProviderSession(
            local_no_billing=True,
            input_estimate=estimate_chat_input,
            max_input_tokens=limit,
            rolling_input_tokens=limit,
            rolling_output_tokens=768,
        )
        with use_provider_session(session):
            workflow = Workflow()
            if limit < estimate:
                with pytest.raises(
                    ProviderBudgetExceeded, match="token_or_cost_budget_exhausted"
                ):
                    asyncio.run(workflow.run())
                assert workflow.requests == []
            else:
                asyncio.run(workflow.run(httpx2.Response(200, json=completion())))
                (admitted,) = workflow.requests
                assert admitted.content == request.content
                assert session.availability().input == 0


@pytest.mark.parametrize("first_v2", [False, True])
@pytest.mark.parametrize("violation", [False, True])
def test_structured_v1_v2_share_provider_state_but_planning_is_distinct(
    first_v2, violation
):
    session = ProviderSession(
        input_estimate=lambda *_: 128,
        local_no_billing=True,
        max_input_tokens=4096,
        rolling_input_tokens=8192,
        rolling_output_tokens=8192,
    )
    settings = LLMSettings.model_construct()
    sent = []

    async def generate(v2, response, *, planner=False):
        def transport(request):
            sent.append(json.loads(request.content))
            return response

        execution = RequestExecutionController(
            RequestPolicy(transport_backoffs=()), max_attempts=4, session=session
        )
        async with make_llm_http_client(
            settings, transport=httpx2.MockTransport(transport)
        ) as client:
            if planner:
                context = SourcePlanningContext(
                    CONTEXT.question, CONTEXT.excerpts, (SourceOffer(ID, "Title"),)
                )
                generator = OllamaGroundedSourcePlanner(
                    settings=settings, client=client, execution=execution
                )
                return await execution.run(
                    lambda: generator.select_source(context=context)
                )
            if v2:
                rag = OllamaRagAnswerGenerator(
                    settings=settings, client=client, execution=execution
                )
                return await execution.run(
                    lambda: rag.generate(context=RagContext(CONTEXT.question, ()))
                )
            grounded = OllamaGroundedAnswerGenerator(
                settings=settings, client=client, execution=execution
            )
            return await execution.run(lambda: grounded.generate(context=CONTEXT))

    def success(v2):
        content = (
            json.dumps(
                {
                    "status": "insufficient_evidence",
                    "text": "Insufficient evidence",
                    "reasoning": "No sources",
                    "missing_information": ["Source"],
                    "cited_chunk_ids": [],
                }
            )
            if v2
            else json.dumps(DRAFT)
        )
        return httpx2.Response(200, json=completion(content))

    async def scenario():
        if violation:
            with pytest.raises(ProviderProtocolError, match="provider_cap_violation"):
                await generate(
                    first_v2,
                    httpx2.Response(
                        200,
                        json=completion(
                            usage={"prompt_tokens": 2, "completion_tokens": 769}
                        ),
                    ),
                )
            expected = 1
        else:
            for v2 in (first_v2, not first_v2, first_v2):
                with pytest.raises(
                    ProviderRequestFailed, match="transport_retries_exhausted"
                ):
                    await generate(v2, httpx2.Response(503))
            expected = 3
        with pytest.raises(ProviderRequestFailed, match="circuit_open"):
            await generate(not first_v2, success(not first_v2))
        assert len(sent) == expected
        await generate(False, httpx2.Response(200, json=completion()), planner=True)
        assert len(sent) == expected + 1 and "tools" in sent[-1]

    asyncio.run(scenario())


@pytest.mark.parametrize("probe", ["malformed", "valid", "transient", "application"])
def test_structured_probe_health_and_telemetry(probe):
    now = 0.0
    session = ProviderSession(
        input_estimate=lambda *_: 128,
        local_no_billing=True,
        clock=lambda: now,
        max_input_tokens=4096,
        rolling_input_tokens=8192,
        rolling_output_tokens=8192,
    )
    lines = []
    writer = Telemetry(TraceSettings.model_construct(), sink=lines.append)

    async def scenario():
        nonlocal now
        for _ in range(3):
            with pytest.raises(ProviderRequestFailed):
                await Workflow(policy=RequestPolicy(transport_backoffs=())).run(
                    httpx2.Response(503)
                )
        now = 30
        responses = {
            "malformed": httpx2.Response(
                200, json={"choices": [{"message": {"role": "assistant"}}]}
            ),
            "valid": httpx2.Response(200, json=completion()),
            "transient": httpx2.Response(503),
            "application": httpx2.Response(
                200, json=completion("invalid application JSON")
            ),
        }
        with span("grounded.answer", telemetry=writer):
            workflow = Workflow(policy=RequestPolicy(transport_backoffs=()))
            if probe in {"malformed", "transient"}:
                with pytest.raises(
                    ProviderProtocolError
                    if probe == "malformed"
                    else ProviderRequestFailed
                ):
                    await workflow.run(responses[probe])
            elif probe == "application":
                await workflow.run(
                    responses[probe], httpx2.Response(200, json=completion())
                )
            else:
                await workflow.run(responses[probe])
        blocked = probe in {"malformed", "transient"}
        subsequent = Workflow()
        if blocked:
            with pytest.raises(ProviderRequestFailed, match="circuit_open"):
                await subsequent.run()
            assert not subsequent.requests
        else:
            await subsequent.run(httpx2.Response(200, json=completion()))

    try:
        with use_provider_session(session):
            asyncio.run(scenario())
    finally:
        writer.close()
    root = [json.loads(line) for line in lines][-1]
    outcome = {"malformed": "inconclusive", "transient": "reopened"}.get(
        probe, "closed"
    )
    assert root["circuit_probes"] == 1
    assert root["circuit_probe_outcomes"] == {
        key: int(key == outcome) for key in ("closed", "reopened", "inconclusive")
    }


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (None, ProviderProtocolError),
        ([], ProviderProtocolError),
        ({"choices": []}, ProviderProtocolError),
        ({"choices": [{}, {}]}, ProviderProtocolError),
        (
            {"choices": [{"message": {"role": "user"}, "finish_reason": "stop"}]},
            ProviderProtocolError,
        ),
        (completion(None), ProviderProtocolError),
        (completion(finish="unexpected"), ProviderProtocolError),
        (completion(finish="content_filter"), AnswerRefused),
        (completion(refusal="declined"), AnswerRefused),
        (completion(finish="length"), AnswerTruncated),
        (completion(finish="tool_calls"), ToolPolicyViolation),
        (completion(tool_calls=[{}]), ToolPolicyViolation),
    ],
)
def test_terminal_completion_outcomes(
    response: object, error: type[GroundedAnswerError]
) -> None:
    workflow = Workflow()
    with pytest.raises(error):
        asyncio.run(workflow.run(httpx2.Response(200, content=json.dumps(response))))
    assert len(workflow.requests) == 1
    assert workflow.client.is_closed


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        ({}, None),
        ({"tool_calls": None, "function_call": None}, None),
        ({"tool_calls": []}, None),
        ({"tool_calls": False}, ProviderProtocolError),
        ({"tool_calls": {}}, ProviderProtocolError),
        ({"tool_calls": 0}, ProviderProtocolError),
        ({"tool_calls": ""}, ProviderProtocolError),
        ({"function_call": {}}, ProviderProtocolError),
        ({"function_call": False}, ProviderProtocolError),
        ({"function_call": 0}, ProviderProtocolError),
        ({"function_call": ""}, ProviderProtocolError),
        ({"function_call": []}, ProviderProtocolError),
        (
            {"function_call": {"name": "unexpected", "arguments": "{}"}},
            ToolPolicyViolation,
        ),
        ({"tool_calls": [{}]}, ToolPolicyViolation),
        ({"finish": "function_call"}, ToolPolicyViolation),
    ],
)
def test_final_tool_metadata(
    metadata: dict, error: type[GroundedAnswerError] | None, retry: bool
) -> None:
    workflow = Workflow()
    responses = [httpx2.Response(200, json=completion("invalid"))] if retry else []
    responses.append(httpx2.Response(200, json=completion(**metadata)))
    if error is None:
        asyncio.run(workflow.run(*responses))
    else:
        with pytest.raises(error):
            asyncio.run(workflow.run(*responses))
    assert len(workflow.requests) == len(responses)
    assert workflow.client.is_closed


@pytest.mark.parametrize(
    ("draft", "reason"),
    [
        ('{"text":"REJECTED_MARKER"', "invalid_json"),
        ('{"a":1,"a":2}', "invalid_json"),
        ('{"a":NaN}', "invalid_json"),
        (json.dumps(dict(DRAFT, extra=True)), "invalid_schema"),
        (json.dumps(dict(DRAFT, text=12)), "invalid_schema"),
        (json.dumps(dict(DRAFT, cited_document_ids=str(ID))), "invalid_schema"),
        (json.dumps(dict(DRAFT, cited_document_ids=[ID.hex])), "invalid_schema"),
        (json.dumps(dict(DRAFT, cited_document_ids=[str(ID)] * 4)), "invalid_schema"),
        (json.dumps(dict(DRAFT, reasoning="x" * 401)), "invalid_schema"),
        (json.dumps(dict(DRAFT, text="   ")), "invalid_invariants"),
        (json.dumps(dict(DRAFT, reasoning="\x00")), "invalid_invariants"),
        (
            json.dumps(dict(DRAFT, missing_information=["missing"])),
            "invalid_invariants",
        ),
        (
            json.dumps(dict(DRAFT, cited_document_ids=[str(ID), str(ID).upper()])),
            "invalid_citations",
        ),
        (
            json.dumps(dict(DRAFT, cited_document_ids=[str(UUID(int=2))])),
            "invalid_citations",
        ),
    ],
)
def test_validation_retry_uses_fixed_feedback(
    draft: str, reason: ValidationReason
) -> None:
    workflow = Workflow()
    result = asyncio.run(
        workflow.run(
            httpx2.Response(200, json=completion(draft)),
            httpx2.Response(200, json=completion()),
        )
    )
    assert result.status == "answered"
    initial, retried = (json.loads(request.content) for request in workflow.requests)
    assert retried["messages"][0] == initial["messages"][0]
    assert json.loads(retried["messages"][1]["content"]) == (
        json.loads(initial["messages"][1]["content"])
        | {"validation_feedback": FEEDBACK[reason]}
    )
    retried["messages"][1] = initial["messages"][1]
    assert retried == initial
    assert b"REJECTED_MARKER" not in workflow.requests[-1].content
    assert workflow.execution.attempts == 2


@pytest.mark.parametrize("planning", [False, True])
@pytest.mark.parametrize("exhausted", [False, True])
def test_transport_retries_are_shared_with_validation(
    planning: bool, exhausted: bool
) -> None:
    workflow = Workflow(cap=5 if planning else 4)
    responses = [httpx2.Response(200)] if planning else []
    responses.extend(
        [
            httpx2.Response(500),
            httpx2.Response(200, json=completion("invalid")),
            httpx2.Response(503),
            httpx2.Response(
                200, json=completion("invalid") if exhausted else completion()
            ),
        ]
    )
    if exhausted:
        with pytest.raises(AnswerValidationExhausted, match="invalid_json"):
            asyncio.run(workflow.run(*responses, planning=planning))
    else:
        assert (
            asyncio.run(workflow.run(*responses, planning=planning)).status
            == "answered"
        )
    assert (
        len(workflow.requests) == workflow.execution.attempts == (5 if planning else 4)
    )
    assert workflow.execution.transport_retries == 2


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_retryable_http_status(status: int) -> None:
    workflow = Workflow()
    assert (
        asyncio.run(
            workflow.run(
                httpx2.Response(status, headers={"Retry-After": "0"}),
                httpx2.Response(200, json=completion()),
            )
        ).status
        == "answered"
    )
    assert len(workflow.requests) == 2


@pytest.mark.parametrize("status", [302, 400, 401, 403, 404, 501])
def test_terminal_http_status(status: int) -> None:
    workflow = Workflow()
    with pytest.raises(ProviderRequestFailed, match=f"http_{status}"):
        asyncio.run(
            workflow.run(httpx2.Response(status, headers={"Location": "/other"}))
        )
    assert len(workflow.requests) == 1


@pytest.mark.parametrize(
    ("failure", "retry", "reason"),
    [
        (httpx2.ConnectTimeout("SYNTHETIC_ERROR"), True, ""),
        (httpx2.ConnectError("SYNTHETIC_ERROR"), False, "connection_error"),
        (httpx2.ReadTimeout("SYNTHETIC_ERROR"), True, ""),
        (httpx2.PoolTimeout("SYNTHETIC_ERROR"), False, "transport_error"),
        (httpx2.WriteTimeout("SYNTHETIC_ERROR"), False, "transport_error"),
        (httpx2.RemoteProtocolError("SYNTHETIC_ERROR"), False, "transport_error"),
    ],
)
def test_transport_error(
    failure: httpx2.RequestError, retry: bool, reason: str
) -> None:
    workflow = Workflow()
    if retry:
        asyncio.run(workflow.run(failure, httpx2.Response(200, json=completion())))
    else:
        with pytest.raises(ProviderRequestFailed, match=reason) as caught:
            asyncio.run(workflow.run(failure))
        assert "SYNTHETIC_ERROR" not in str(caught.value)
        assert caught.value.__suppress_context__
    assert len(workflow.requests) == (2 if retry else 1)


def test_refusal_cause_is_retryable_and_exhausts_shared_retries() -> None:
    failure = httpx2.ConnectError("SYNTHETIC_ERROR")
    failure.__cause__ = ConnectionRefusedError(errno.ECONNREFUSED, "SYNTHETIC_CAUSE")
    workflow = Workflow()
    with pytest.raises(ProviderRequestFailed, match="transport_retries_exhausted"):
        asyncio.run(workflow.run(failure, httpx2.Response(503), httpx2.Response(500)))
    assert len(workflow.requests) == 3


@pytest.mark.parametrize(
    ("context", "error"),
    [
        (replace(CONTEXT, question=" "), AnswerInputInvalid),
        (replace(CONTEXT, question="\ud800"), AnswerInputInvalid),
        (replace(CONTEXT, question="x\x00"), AnswerInputInvalid),
        (replace(CONTEXT, question="é" * 192 + "x"), AnswerInputTooLarge),
        (
            replace(CONTEXT, excerpts=(DocumentExcerpt(ID, "é" * 512 + "x"),)),
            AnswerInputTooLarge,
        ),
        (
            replace(
                CONTEXT,
                excerpts=(
                    DocumentExcerpt(ID, "é" * 384),
                    DocumentExcerpt(ID, "é" * 384 + "x"),
                ),
            ),
            AnswerInputTooLarge,
        ),
        (replace(CONTEXT, excerpts=CONTEXT.excerpts * 4), AnswerInputTooLarge),
    ],
)
def test_rejects_bad_input_without_attempt(
    context: GroundedAnswerContext, error: type[GroundedAnswerError]
) -> None:
    workflow = Workflow()
    with pytest.raises(error):
        asyncio.run(workflow.run(context=context))
    assert workflow.requests == []
    assert workflow.execution.attempts == 0


def test_source_limits_at_boundary() -> None:
    context = GroundedAnswerContext(
        "é" * 192,
        (
            DocumentExcerpt(ID, "é" * 512),
            DocumentExcerpt(ID, "é" * 255),
            DocumentExcerpt(ID, "é"),
        ),
    )
    workflow = Workflow()
    assert asyncio.run(
        workflow.run(httpx2.Response(200, json=completion()), context=context)
    )
    assert len(workflow.requests) == 1


def test_measures_serialized_body_and_reserves_largest_feedback() -> None:
    context = replace(CONTEXT, excerpts=(DocumentExcerpt(ID, 'é"\\' * 170),))
    original = Workflow()
    asyncio.run(
        original.run(
            httpx2.Response(200, json=completion(json.dumps(dict(DRAFT, text=" ")))),
            httpx2.Response(200, json=completion()),
            context=context,
        )
    )
    exact = len(original.requests[-1].content)
    assert 2048 <= exact <= original.settings.max_request_bytes
    for limit in (exact, exact - 1):
        workflow = Workflow(
            settings=LLMSettings(_env_file=None, max_request_bytes=limit)
        )
        response = httpx2.Response(200, json=completion())
        if limit == exact:
            rejected = httpx2.Response(
                200, json=completion(json.dumps(dict(DRAFT, text=" ")))
            )
            assert asyncio.run(workflow.run(rejected, response, context=context))
            assert len(workflow.requests[-1].content) == exact
        else:
            assert len(original.requests[0].content) < limit
            with pytest.raises(AnswerInputTooLarge, match="request_bytes_exceeded"):
                asyncio.run(workflow.run(response, context=context))
            assert workflow.execution.attempts == 0


class TrackedStream(httpx2.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.reads = 0
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            self.reads += 1
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.parametrize("length", [None, "1", "65537"])
@pytest.mark.parametrize("overflow", [False, True])
def test_bounded_stream(length: str | None, overflow: bool) -> None:
    start = json.dumps(completion()).encode()
    body = start.ljust(65_536 + int(overflow), b" ")
    stream = TrackedStream([body[:32_768], body[32_768:]])
    headers = {"Content-Length": length} if length is not None else {}
    workflow = Workflow()
    response = httpx2.Response(200, headers=headers, stream=stream)
    if overflow or length == "65537":
        with pytest.raises(ProviderProtocolError, match="response_too_large"):
            asyncio.run(workflow.run(response))
    else:
        assert asyncio.run(workflow.run(response))
    assert stream.reads == (0 if length == "65537" else 2)
    assert stream.closed


@pytest.mark.parametrize(
    ("headers", "body", "reason"),
    [
        ({"Content-Encoding": "gzip"}, b"not-gzip", "unexpected_encoding"),
        ({}, b"\xff", "invalid_envelope_json"),
        ({}, b'{"a":1,"a":2}', "invalid_envelope_json"),
        ({}, b'{"a":Infinity}', "invalid_envelope_json"),
    ],
)
def test_rejects_unsafe_envelope(
    headers: dict[str, str], body: bytes, reason: str
) -> None:
    stream = TrackedStream([body])
    with pytest.raises(ProviderProtocolError, match=reason):
        asyncio.run(
            Workflow().run(httpx2.Response(200, headers=headers, stream=stream))
        )
    assert stream.closed


class WaitingStream(TrackedStream):
    def __init__(self, entered: asyncio.Event) -> None:
        super().__init__([])
        self.entered = entered

    async def __aiter__(self):
        yield b"{"
        self.entered.set()
        await asyncio.Future()
        yield b"}"


def test_active_attempt_timeout_closes_local_stream_before_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempt_timers: list[asyncio.Timeout] = []
    timeout = asyncio.timeout

    def capture(seconds: float | None) -> asyncio.Timeout:
        timer = timeout(seconds)
        if seconds == 75:
            attempt_timers.append(timer)
        return timer

    monkeypatch.setattr(asyncio, "timeout", capture)

    async def verify() -> None:
        entered = asyncio.Event()
        stream = WaitingStream(entered)
        settings = LLMSettings(_env_file=None)
        execution = RequestExecutionController(
            RequestPolicy(), max_attempts=4, sleep=record_delay
        )

        def respond(_request: httpx2.Request) -> httpx2.Response:
            if execution.attempts == 1:
                return httpx2.Response(200, stream=stream)
            assert execution.attempts == 2 and stream.closed
            return httpx2.Response(200, json=completion())

        async with (
            timeout(2),
            make_llm_http_client(
                settings, transport=httpx2.MockTransport(respond)
            ) as client,
        ):
            generator = OllamaGroundedAnswerGenerator(
                settings=settings, client=client, execution=execution
            )
            async with asyncio.TaskGroup() as tasks:
                result = tasks.create_task(
                    execution.run(lambda: generator.generate(context=CONTEXT))
                )
                await entered.wait()
                (first,) = attempt_timers
                first.reschedule(asyncio.get_running_loop().time())
            assert result.result().status == "answered"
            assert stream.closed
            assert execution.attempts == 2
            assert execution.transport_retries == 1
            assert len(attempt_timers) == 2

    asyncio.run(verify())


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("backoff", [False, True])
def test_active_deadline_and_external_cancellation(
    external: bool, backoff: bool
) -> None:
    async def run() -> None:
        entered = asyncio.Event()
        stream = WaitingStream(entered)
        calls = 0

        async def sleep(_delay: float) -> None:
            entered.set()
            await asyncio.Future()

        def respond(_request: httpx2.Request) -> httpx2.Response:
            nonlocal calls
            calls += 1
            return httpx2.Response(503 if backoff else 200, stream=stream)

        settings = LLMSettings(_env_file=None)
        execution = RequestExecutionController(
            RequestPolicy(timeout_seconds=1), max_attempts=4, sleep=sleep
        )

        async def invoke() -> None:
            async with client:
                generator = OllamaGroundedAnswerGenerator(
                    settings=settings,
                    client=client,
                    execution=execution,
                )
                await execution.run(lambda: generator.generate(context=CONTEXT))

        client = make_llm_http_client(settings, transport=httpx2.MockTransport(respond))
        task = asyncio.create_task(invoke())
        await asyncio.wait_for(entered.wait(), 2)
        if external:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(AnswerDeadlineExceeded, match="deadline_expired"):
                await task
        assert calls == execution.attempts == 1
        assert stream.closed and client.is_closed

    asyncio.run(run())


def test_timely_read_chunks_still_share_overall_deadline() -> None:
    class PacedStream(TrackedStream):
        async def __aiter__(self):
            while True:
                await asyncio.sleep(0.02)
                self.reads += 1
                yield b" "

    stream = PacedStream([])
    workflow = Workflow(policy=RequestPolicy(timeout_seconds=1, read_timeout=0.25))
    with pytest.raises(AnswerDeadlineExceeded, match="deadline_expired"):
        asyncio.run(workflow.run(httpx2.Response(200, stream=stream)))
    assert stream.reads > 1
    assert stream.closed and workflow.client.is_closed
    assert workflow.execution.attempts == 1
    assert workflow.requests[0].extensions["timeout"]["read"] == 0.25


def test_diagnostics_aggregate_partial_usage_without_leaking(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="httpcore2.http11")
    settings = LLMSettings(
        _env_file=None,
        base_url="https://synthetic-url-marker.test/v1",
        api_key=SecretStr("synthetic-key-marker"),
    )
    workflow = Workflow(settings=settings)
    asyncio.run(
        workflow.run(
            httpx2.Response(
                200,
                json=completion(
                    "synthetic-body-marker",
                    usage={"prompt_tokens": 0, "total_tokens": -1},
                ),
                extensions={"reason_phrase": b"synthetic-reason-marker"},
            ),
            httpx2.Response(
                200,
                json=completion(
                    usage={"completion_tokens": 3, "total_tokens": True},
                ),
            ),
        )
    )
    for marker in (
        "synthetic-url-marker",
        "synthetic-key-marker",
        "synthetic-body-marker",
        "synthetic-reason-marker",
        CONTEXT.question,
        CONTEXT.excerpts[0].text,
    ):
        assert marker not in caplog.text
    assert (
        "usage_attempts=2 prompt_tokens=0 completion_tokens=3 total_tokens=unavailable"
        in caplog.text
    )
    assert logging.getLogger("httpx2").getEffectiveLevel() >= logging.WARNING
    assert logging.getLogger("httpcore2").getEffectiveLevel() >= logging.WARNING
    assert logging.getLogger("httpcore2.http11").getEffectiveLevel() >= logging.WARNING


def test_factory_disables_environment_redirects_and_transport_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = httpx2.AsyncHTTPTransport
    transport_options = []

    def transport(**kwargs):
        transport_options.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", transport)

    async def run() -> None:
        async with make_llm_http_client(LLMSettings(_env_file=None)) as client:
            assert client.trust_env is False
            assert client.follow_redirects is False

    asyncio.run(run())
    assert transport_options == [{"retries": 0, "trust_env": False}]


@pytest.mark.parametrize("recover", [True, False])
def test_installed_refusal_mapping(
    monkeypatch: pytest.MonkeyPatch, recover: bool
) -> None:
    import anyio

    attempts = 0
    delays: list[float] = []

    async def connect(**kwargs: object):
        nonlocal attempts
        attempts += 1
        if recover and attempts == 2:
            return SyntheticSocket()
        try:
            raise ConnectionRefusedError(errno.ECONNREFUSED, "synthetic refusal")
        except ConnectionRefusedError as cause:
            raise OSError("synthetic aggregate") from cause

    async def sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(anyio, "connect_tcp", connect)
    settings = LLMSettings(_env_file=None)
    execution = RequestExecutionController(
        RequestPolicy(), max_attempts=4, sleep=sleep, jitter=lambda: 1.0
    )

    async def run() -> None:
        async with make_llm_http_client(settings) as client:
            generator = OllamaGroundedAnswerGenerator(
                settings=settings, client=client, execution=execution
            )
            answer = await execution.run(lambda: generator.generate(context=CONTEXT))
            assert answer.status == "answered"

    if recover:
        asyncio.run(run())
        assert attempts == 2 and delays == [0.5]
    else:
        with pytest.raises(ProviderRequestFailed, match="transport_retries_exhausted"):
            asyncio.run(run())
        assert attempts == 3 and delays == [0.5, 1]


class SyntheticSocket:
    def __init__(self) -> None:
        self.closed = False
        self.handshake = asyncio.Event()

    async def send(self, item: bytes) -> None:
        if item.startswith(b"\x16"):
            self.handshake.set()

    async def receive(self, max_bytes: int = 65536) -> bytes:
        if self.handshake.is_set():
            await asyncio.Future()
        body = json.dumps(completion()).encode()
        return (
            b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: "
            + str(len(body)).encode()
            + b"\r\n\r\n"
            + body
        )

    async def aclose(self) -> None:
        self.closed = True

    def extra(self, attribute: object, default: object = None) -> object:
        return default


@pytest.mark.parametrize("mode", ["deadline", "external", "connect_timeout"])
def test_tls_handshake_cleanup(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    import anyio

    sockets: list[SyntheticSocket] = []
    connected = asyncio.Event()

    async def connect(**kwargs: object) -> SyntheticSocket:
        stream = SyntheticSocket()
        sockets.append(stream)
        connected.set()
        return stream

    monkeypatch.setattr(anyio, "connect_tcp", connect)
    settings = LLMSettings(_env_file=None, base_url="https://synthetic.test/v1")
    policy = RequestPolicy(
        timeout_seconds=1 if mode == "deadline" else 10,
        connect_timeout=0.1 if mode == "connect_timeout" else 3,
    )
    execution = RequestExecutionController(policy, max_attempts=4, sleep=record_delay)

    async def run() -> None:
        async with make_llm_http_client(settings) as client:
            generator = OllamaGroundedAnswerGenerator(
                settings=settings, client=client, execution=execution
            )
            task = asyncio.create_task(
                execution.run(lambda: generator.generate(context=CONTEXT))
            )
            if mode == "external":
                await asyncio.wait_for(connected.wait(), 2)
                await asyncio.wait_for(sockets[0].handshake.wait(), 2)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif mode == "deadline":
                with pytest.raises(AnswerDeadlineExceeded):
                    await task
            else:
                with pytest.raises(
                    ProviderRequestFailed, match="transport_retries_exhausted"
                ):
                    await task
        assert client.is_closed
        assert len(sockets) == (3 if mode == "connect_timeout" else 1)
        assert all(stream.handshake.is_set() and stream.closed for stream in sockets)

    asyncio.run(run())


@pytest.mark.parametrize("external", [True, False], ids=["external", "deadline"])
def test_tls_close_failure_preserves_cancellation(
    external: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import traceback

    import anyio

    marker = "SYNTHETIC_TLS_CLOSE_FAILURE"

    class FailingSocket(SyntheticSocket):
        close_attempts = 0

        async def aclose(self) -> None:
            self.close_attempts += 1
            await asyncio.sleep(0)
            raise OSError(marker)

    stream = FailingSocket()

    async def connect(**kwargs: object) -> SyntheticSocket:
        return stream

    monkeypatch.setattr(anyio, "connect_tcp", connect)
    settings = LLMSettings(_env_file=None, base_url="https://synthetic.test/v1")
    execution = RequestExecutionController(
        RequestPolicy(timeout_seconds=10 if external else 1), max_attempts=4
    )

    async def run() -> None:
        client = make_llm_http_client(settings)

        async def invoke() -> None:
            async with client:
                generator = OllamaGroundedAnswerGenerator(
                    settings=settings, client=client, execution=execution
                )
                await execution.run(lambda: generator.generate(context=CONTEXT))

        task = asyncio.create_task(invoke())
        await asyncio.wait_for(stream.handshake.wait(), 2)
        if external:
            task.cancel()
        expected = asyncio.CancelledError if external else AnswerDeadlineExceeded
        with pytest.raises(expected) as caught:
            await task
        assert marker not in "".join(traceback.format_exception(caught.value))
        assert client.is_closed
        assert execution.attempts == 1 and execution.transport_retries == 0
        assert stream.close_attempts == 1 and not stream.closed

    asyncio.run(run())
    assert caplog.messages.count("phase=tls_cleanup outcome=close_failed") == 1
    assert marker not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.parametrize(
    "error",
    [
        httpx2.ReadTimeout,
        httpx2.ConnectTimeout,
        httpx2.ConnectError,
        httpx2.RemoteProtocolError,
    ],
)
def test_deadline_collision_traceback(
    error: type[httpx2.RequestError], monkeypatch: pytest.MonkeyPatch
) -> None:
    import traceback

    workflow = Workflow()
    original = workflow.execution.remaining
    marker = "SYNTHETIC_TRANSPORT_DIAGNOSTIC"

    def remaining() -> float:
        if workflow.requests:
            raise AnswerDeadlineExceeded("deadline_expired")
        return original()

    monkeypatch.setattr(workflow.execution, "remaining", remaining)
    with pytest.raises(AnswerDeadlineExceeded) as caught:
        asyncio.run(workflow.run(error(marker)))
    assert marker not in "".join(traceback.format_exception(caught.value))
    assert workflow.client.is_closed and len(workflow.requests) == 1


@pytest.mark.parametrize(
    "kind", ["refused", "mixed", "unknown", "certificate", "protocol", "cycle"]
)
def test_grouped_connection_failures(kind: str) -> None:
    import ssl

    error = httpx2.ConnectError("synthetic connection failure")
    refused = ConnectionRefusedError(errno.ECONNREFUSED, "synthetic refusal")
    others: dict[str, Exception] = {
        "refused": ConnectionRefusedError(errno.ECONNREFUSED, "another refusal"),
        "mixed": OSError(errno.ENETUNREACH, "unreachable"),
        "unknown": OSError("ambiguous"),
        "certificate": ssl.SSLCertVerificationError("certificate failure"),
        "protocol": httpx2.RemoteProtocolError("protocol failure"),
        "cycle": error,
    }
    error.__context__ = ExceptionGroup("synthetic addresses", [refused, others[kind]])
    workflow = Workflow()
    if kind == "refused":
        asyncio.run(workflow.run(error, httpx2.Response(200, json=completion())))
        assert len(workflow.requests) == 2
    else:
        with pytest.raises(ProviderRequestFailed, match="connection_error"):
            asyncio.run(workflow.run(error))
        assert len(workflow.requests) == 1
        assert workflow.execution.transport_retries == 0


def test_endpoint_includes_completion_suffix_in_httpx2_limit() -> None:
    import traceback

    from app.domain.grounded_answers import AnswerConfigurationInvalid

    prefix = "https://synthetic.test/marker/"
    suffix = "/chat/completions"
    base = prefix.ljust(65_536 - len(suffix), "a")
    settings = LLMSettings(_env_file=None, base_url=base)
    workflow = Workflow(settings=settings)
    asyncio.run(workflow.run(httpx2.Response(200, json=completion())))
    assert str(workflow.requests[0].url) == base + suffix

    oversized = LLMSettings(_env_file=None, base_url=base + "a")
    assert httpx2.URL(oversized.base_url)
    with pytest.raises(
        AnswerConfigurationInvalid, match="invalid_provider_endpoint"
    ) as caught:
        make_llm_http_client(oversized)
    assert prefix not in "".join(traceback.format_exception(caught.value))


CALL = {
    "type": "function",
    "id": "é" * 64,
    "function": {"name": "get_source_excerpt", "arguments": "{"},
}


@pytest.mark.parametrize(
    "calls",
    [
        [{k: v for k, v in CALL.items() if k != "id"}],
        *[
            [dict(CALL, id=value)]
            for value in (None, 1, "", "   ", "a\n", "é" * 64 + "a")
        ],
        [dict(CALL, type="other")],
        [dict(CALL, function=None)],
        [dict(CALL, function={"name": "x", "arguments": {}})],
        [dict(CALL, function={"name": "", "arguments": "{}"})],
        [],
        "invalid",
        [CALL, CALL],
        [CALL],
    ],
)
def test_planner_envelope(calls: object) -> None:
    workflow = Workflow()
    context = SourcePlanningContext(
        CONTEXT.question, CONTEXT.excerpts, (SourceOffer(UUID(int=2), "Title"),)
    )

    def handle(request: httpx2.Request) -> httpx2.Response:
        workflow.requests.append(request)
        return httpx2.Response(
            200, json=completion(None, finish="tool_calls", tool_calls=calls)
        )

    async def run() -> None:
        async with make_llm_http_client(
            workflow.settings, transport=httpx2.MockTransport(handle)
        ) as client:
            workflow.execution.enable_planning()
            planner = OllamaGroundedSourcePlanner(
                settings=workflow.settings, client=client, execution=workflow.execution
            )
            if calls == [CALL]:
                assert await planner.select_source(context=context) == ToolCallProposal(
                    "é" * 64, "get_source_excerpt", "{"
                )
            else:
                with pytest.raises(
                    ToolPolicyViolation
                    if calls == [CALL, CALL]
                    else ProviderProtocolError
                ):
                    await planner.select_source(context=context)

    asyncio.run(workflow.execution.run(run))
    assert len(workflow.requests) == 1


def test_exchange_must_equal_evidence() -> None:
    workflow = Workflow()
    exchange = ToolExchange(
        ToolCallProposal("a", "get_source_excerpt", "{}"),
        DocumentExcerpt(UUID(int=2), "hidden"),
    )
    with pytest.raises(AnswerInputInvalid):
        asyncio.run(workflow.run(context=replace(CONTEXT, tool_exchange=exchange)))
    assert workflow.execution.attempts == 0
