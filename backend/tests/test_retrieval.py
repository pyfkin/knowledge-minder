import asyncio
import json
import logging
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
from uuid import uuid4

import httpcore2
import httpx2
import pytest
from pydantic import ValidationError

from app.adapters.embeddings import OllamaEmbeddingAdapter, make_embedding_http_client
from app.adapters.request_execution import RequestExecutionController, RequestPolicy
from app.core.config import EmbeddingSettings, load_embedding_settings
from app.domain.grounded_answers import (
    AnswerConfigurationInvalid,
    AnswerDeadlineExceeded,
    ProviderBudgetExceeded,
    ProviderProtocolError,
    ProviderRequestFailed,
)
from app.domain.retrieval import (
    ACTIVE_PROFILE as P,
)
from app.domain.retrieval import (
    EmbeddingPort,
    Embeddings,
    Purpose,
    RetrievedChunk,
    RetrieverPort,
    SearchQuery,
    content_hash,
)

ID = uuid4()
Q = SearchQuery("x", "a.0_-", (ID,), P.profile_hash)
C = RetrievedChunk(uuid4(), ID, 0, "", "body", 1.0)
V = [1] + [0] * 1023
MODEL = {"name": P.model, "digest": P.digest, "details": {"quantization_level": "Q8_0"}}
TAGS = {"models": [MODEL]}
OK = {"model": P.model, "embeddings": [V]}


def test_ports_and_profile() -> None:
    class Fake:
        async def embed(
            self, *, texts: tuple[str, ...], purpose: Purpose
        ) -> Embeddings:
            return (tuple(map(float, V)),)

        async def retrieve(self, *, query: SearchQuery) -> tuple[RetrievedChunk, ...]:
            if query.profile_hash != P.profile_hash:
                raise AnswerConfigurationInvalid("incompatible_profile")
            return (C,) if ID in query.document_ids else ()

    embedder: EmbeddingPort = Fake()
    retriever: RetrieverPort = Fake()
    assert asyncio.run(embedder.embed(texts=("x",), purpose="query"))[0][0] == 1
    assert asyncio.run(retriever.retrieve(query=Q)) == (C,)
    assert (
        asyncio.run(retriever.retrieve(query=replace(Q, document_ids=(uuid4(),)))) == ()
    )
    with pytest.raises(AnswerConfigurationInvalid):
        asyncio.run(retriever.retrieve(query=replace(Q, profile_hash="0" * 64)))
    for obj in (P, Q, C):
        with pytest.raises(FrozenInstanceError):
            setattr(obj, next(iter(vars(obj))), None)
    assert (
        P.profile_hash
        == "1e2f1264bf75726b8c9b478145630d0555779e4bbde7c04d8f75b14f318f8434"
    )
    assert (
        P.index_fingerprint("Å", "a" * 64)
        == "32104d038fadf9ec4ed5d1d77f0089b4c18226cb590e52a7453da78ba14dc322"
    )
    assert content_hash("x ") != content_hash("x")
    for changed in (
        replace(P, provider="other"),
        replace(P, model="other"),
        replace(P, digest="0" * 64),
        replace(P, dimensions=512),
        replace(P, query_prefix="other"),
        replace(P, document_format="other"),
        replace(P, chunking="other"),
        replace(P, header="other"),
        replace(P, normalization="other"),
    ):
        assert changed.profile_hash != P.profile_hash
    assert P.format_document("", " body ") == " body "
    assert replace(
        Q,
        text="é" * 192,
        service_name="0" * 64,
        document_ids=tuple(uuid4() for _ in range(6)),
        limit=1,
    )
    assert replace(C, content="é" * 384, context_header="é" * 64)


@pytest.mark.parametrize(
    "changes",
    [{"text": x} for x in (" ", "\0", "\ud800", "é" * 193, 1)]
    + [{"service_name": x} for x in ("", "a\n", "A", "-a", "а", "x" * 65)]
    + [
        {"document_ids": x}
        for x in ((), (ID, ID), [ID], ("x",), tuple(uuid4() for _ in range(7)))
    ]
    + [{"limit": x} for x in (True, 0, 4, 1.0)]
    + [{"profile_hash": "A" * 64}],
)
def test_bad_query(changes):
    with pytest.raises(ValueError):
        replace(Q, **changes)


@pytest.mark.parametrize(
    "changes",
    [{"score": x} for x in (True, 1, float("inf"), float("nan"), 0.0, -1.0)]
    + [
        {"ordinal": True},
        {"ordinal": -1},
        {"context_header": "é" * 65},
        {"content": " "},
        {"content": "x" * 769},
        {"chunk_id": str(ID)},
    ],
)
def test_bad_chunk(changes):
    with pytest.raises(ValueError):
        replace(C, **changes)


@pytest.mark.parametrize(
    "origin",
    [
        "https://127.0.0.1",
        "http://localhost",
        "http://10.0.0.1",
        "http://127.0.0.1:0",
        "http://127.0.0.1/path",
        "http://127.0.0.1?",
        "http://127.0.0.1#",
        "http://private@127.0.0.1",
    ],
)
def test_origin(origin, monkeypatch):
    monkeypatch.setitem(EmbeddingSettings.model_config, "env_file", None)
    monkeypatch.setenv("EMBEDDING_BASE_URL", origin)
    with pytest.raises(ValidationError):
        EmbeddingSettings(_env_file=None)
    with pytest.raises(AnswerConfigurationInvalid) as exc:
        load_embedding_settings()
    assert origin not in str(exc.value)
    assert (
        EmbeddingSettings(_env_file=None, base_url="http://[::1]:12/").base_url
        == "http://[::1]:12"
    )


class Batch:
    def __init__(self, *responses, outstanding=2):
        self.sent = []
        self.delays = []

        async def sleep(delay):
            assert responses[len(self.sent) - 1].is_closed
            self.delays.append(delay)

        self.control = RequestExecutionController(
            RequestPolicy(),
            max_attempts=4,
            outstanding=outstanding,
            sleep=sleep,
            jitter=lambda: 1.0,
        )

        def handle(request):
            self.sent.append(request)
            assert len(self.sent) == self.control.attempts
            response = responses[len(self.sent) - 1]
            if isinstance(response, Exception):
                raise response
            return response

        self.client = make_embedding_http_client(
            EmbeddingSettings(_env_file=None), transport=httpx2.MockTransport(handle)
        )

    async def run(
        self, texts: tuple[str, ...] = ("private",), purpose: Purpose = "query"
    ) -> Embeddings:
        async with self.client:
            port: EmbeddingPort = OllamaEmbeddingAdapter(
                client=self.client, execution=self.control
            )
            return await self.control.run(
                lambda: port.embed(texts=texts, purpose=purpose)
            )


def reply(value):
    return httpx2.Response(200, json=value)


@pytest.mark.parametrize(
    "purpose,texts",
    [
        ("query", ("Query:é",)),
        ("query", ("é" * 192,)),
        ("document", (P.format_document("\x01" * 128, "\x01" * 768),) * 4),
    ],
)
def test_wire(purpose, texts):
    vectors = [V[i:] + V[:i] for i in range(len(texts))]
    batch = Batch(
        reply({"models": [dict(MODEL, digest="sha256:" + P.digest)]}),
        reply(dict(OK, embeddings=vectors)),
    )
    result = asyncio.run(batch.run(texts, purpose))
    assert result == tuple(tuple(v) for v in vectors) and type(result[0][0]) is float
    get, post = batch.sent
    assert [(r.method, str(r.url)) for r in batch.sent] == [
        ("GET", "http://127.0.0.1:11434/api/tags"),
        ("POST", "http://127.0.0.1:11434/api/embed"),
    ]
    assert not get.content and all(
        "authorization" not in r.headers and r.headers["accept-encoding"] == "identity"
        for r in batch.sent
    )
    expected = [
        (
            "Instruct: Given a question, retrieve the passage that answers it.\nQuery:"
            if purpose == "query"
            else ""
        )
        + t
        for t in texts
    ]
    assert (
        post.content
        == json.dumps(
            {"model": P.model, "input": expected, "truncate": False},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    )
    assert len(post.content) <= 24576 and batch.client.is_closed


@pytest.mark.parametrize(
    "texts,purpose",
    [
        ((), "query"),
        (("x",) * 5, "document"),
        (("x",), "other"),
        (("é" * 193,), "query"),
        (("x" * 898,), "document"),
        ((" ",), "query"),
        (("x\0",), "query"),
        (["x"], "query"),
    ],
)
def test_invalid_batch(texts, purpose):
    batch = Batch()
    with pytest.raises(ValueError):
        asyncio.run(batch.run(texts, purpose))
    assert not batch.sent


@pytest.mark.parametrize(
    "inventory,error",
    [
        (None, ProviderProtocolError),
        ({"models": [{}]}, ProviderProtocolError),
        ({"models": []}, AnswerConfigurationInvalid),
        ({"models": [MODEL, MODEL]}, AnswerConfigurationInvalid),
        ({"models": [dict(MODEL, digest="private")]}, AnswerConfigurationInvalid),
        ({"models": [dict(MODEL, details={})]}, AnswerConfigurationInvalid),
    ],
)
def test_inventory(inventory, error, caplog):
    caplog.set_level(logging.DEBUG)
    batch = Batch(reply(inventory))
    with pytest.raises(error) as exc:
        asyncio.run(batch.run())
    assert len(batch.sent) == 1 and "private" not in str(exc.value) + caplog.text


@pytest.mark.parametrize(
    "payload",
    [
        b'{"model":"x",' + json.dumps(OK).encode()[1:],
        b"NaN",
        b"\xff",
        json.dumps(dict(OK, model="other")).encode(),
    ]
    + [
        json.dumps(dict(OK, embeddings=x)).encode()
        for x in (
            [],
            [V, V],
            [V[:-1]],
            [[0] * 1024],
            [[True] + V[1:]],
            [["1"] + V[1:]],
            [[1.0011] + V[1:]],
            [[0.9989] + V[1:]],
            [[10**400] + V[1:]],
        )
    ]
    + [json.dumps(OK).encode().replace(b"[1,", b"[1e999,")],
)
def test_protocol(payload):
    batch = Batch(reply(TAGS), httpx2.Response(200, content=payload))
    with pytest.raises(ProviderProtocolError):
        asyncio.run(batch.run())
    assert len(batch.sent) == 2


@pytest.mark.parametrize("tags,cap", [(True, 524288), (False, 131072)])
@pytest.mark.parametrize("mode", ["exact", "encoding", "declared", "actual"])
def test_response_limits(tags, cap, mode):
    payload = json.dumps(TAGS if tags else OK).encode().ljust(cap + (mode == "actual"))
    headers = {
        "encoding": {"Content-Encoding": "unknown"},
        "declared": {"Content-Length": str(cap + 1)},
    }.get(mode, {})
    response = httpx2.Response(200, stream=httpx2.ByteStream(payload), headers=headers)
    batch = Batch(response if tags else reply(TAGS), reply(OK) if tags else response)
    if mode == "exact":
        asyncio.run(batch.run())
    else:
        with pytest.raises(ProviderProtocolError):
            asyncio.run(batch.run())
    assert response.is_closed


@pytest.mark.parametrize("norm", [0.999, 1.001])
def test_retry(norm):
    batch = Batch(
        httpx2.Response(429, headers={"Retry-After": "2"}),
        reply(TAGS),
        httpx2.Response(503),
        reply(dict(OK, embeddings=[[norm] + V[1:]])),
    )
    assert asyncio.run(batch.run())[0][0] == norm
    assert [r.method for r in batch.sent] == ["GET", "GET", "POST", "POST"]
    assert batch.delays == [2, 1] and batch.control.outstanding == 0


def test_transport_errors_and_reservation():
    batch = Batch(httpx2.Response(503), outstanding=4)
    with pytest.raises(ProviderBudgetExceeded):
        asyncio.run(batch.run())
    assert len(batch.sent) == 1 and not batch.delays and batch.control.outstanding == 3
    for failure in (httpx2.Response(400), httpx2.ReadTimeout("private")):
        batch = Batch(reply(TAGS), failure)
        with pytest.raises(ProviderRequestFailed) as exc:
            asyncio.run(batch.run())
        assert (
            len(batch.sent) == 2
            and not batch.delays
            and "private" not in str(exc.value)
        )


@pytest.mark.parametrize("phase", ["GET", "POST", "read", "delay", "deadline"])
def test_interruption(phase):
    async def verify():
        started = asyncio.Event()

        async def block(*args):
            started.set()
            await asyncio.Future()

        class Stream(httpx2.AsyncByteStream):
            closed = False

            async def __aiter__(self):
                yield b"{"
                await block()

            async def aclose(self):
                self.closed = True

        stream = Stream()

        async def handle(request):
            if phase == request.method or phase == "deadline":
                await block()
            if phase == "delay":
                return httpx2.Response(503)
            if request.method == "GET":
                return reply(TAGS)
            return httpx2.Response(200, stream=stream)

        control = RequestExecutionController(
            RequestPolicy(timeout_seconds=0.1 if phase == "deadline" else 180),
            max_attempts=4,
            outstanding=2,
            sleep=block,
        )
        async with make_embedding_http_client(
            EmbeddingSettings(_env_file=None), transport=httpx2.MockTransport(handle)
        ) as client:
            port = OllamaEmbeddingAdapter(client=client, execution=control)
            task = asyncio.create_task(
                control.run(lambda: port.embed(texts=("x",), purpose="query"))
            )
            await asyncio.wait_for(started.wait(), 2)
            if phase != "deadline":
                task.cancel()
            with pytest.raises(
                AnswerDeadlineExceeded
                if phase == "deadline"
                else asyncio.CancelledError
            ):
                await task
        assert client.is_closed and control.attempts == (
            2 if phase in ("POST", "read") else 1
        )
        assert phase != "read" or stream.closed

    asyncio.run(verify())


def test_shared_reservations():
    async def verify():
        delays = []

        async def record(delay):
            delays.append(delay)

        control = RequestExecutionController(
            RequestPolicy(),
            max_attempts=5,
            outstanding=3,
            sleep=record,
            jitter=lambda: 1.0,
        )

        async def operation():
            control.reserve_attempt()
            for _ in range(2):
                await control.retry_transport()
                control.reserve_attempt(first=False)
            assert control.outstanding == 2
            with pytest.raises(ProviderRequestFailed):
                await control.retry_transport()
            with pytest.raises(ProviderBudgetExceeded):
                control.reserve_attempt(first=False)
            with pytest.raises(ProviderBudgetExceeded):
                control.allow_validation_retry()
            control.reserve_attempt()
            control.reserve_attempt()
            assert (control.attempts, control.outstanding) == (5, 0)

        await control.run(operation)
        assert delays == [0.5, 1]

    asyncio.run(verify())


def test_identity_rechecked_and_drift_stops_second_post():
    batch = Batch(
        reply(TAGS), reply(OK), reply({"models": [dict(MODEL, digest="changed")]})
    )

    async def verify():
        async with batch.client:
            port = OllamaEmbeddingAdapter(client=batch.client, execution=batch.control)

            async def operation():
                for _ in range(2):
                    await port.embed(texts=("a",), purpose="document")

            with pytest.raises(AnswerConfigurationInvalid):
                await batch.control.run(operation)

    asyncio.run(verify())
    assert [r.method for r in batch.sent] == ["GET", "POST", "GET"]


def test_serialized_cap(monkeypatch):
    from app.domain.grounded_answers import AnswerInputTooLarge

    monkeypatch.setattr(
        "app.adapters.embeddings._json_bytes", lambda value: b"x" * 24577
    )
    batch = Batch()
    with pytest.raises(AnswerInputTooLarge):
        asyncio.run(batch.run())
    assert not batch.sent


def test_invalid_embedding_config_does_not_affect_health_or_openapi(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app

    monkeypatch.setenv("EMBEDDING_BASE_URL", "invalid")
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        schema = client.get("/openapi.json").json()
        v2 = schema["paths"].pop("/api/v2/answers")["post"]
        assert v2["responses"]["200"]["content"].keys() == {"text/event-stream"}
        request = schema["components"]["schemas"].pop("RagAnswerRequest")
        assert "service_name" in request["required"]
        assert "service_name" not in json.dumps(schema)
        assert not any("embed" in path for path in schema["paths"])


@pytest.mark.usefixtures("synthetic_provider")
def test_two_clients_share_five_sends():
    from app.adapters.ollama import OllamaGroundedAnswerGenerator, make_llm_http_client
    from app.core.config import LLMSettings
    from app.domain.grounded_answers import DocumentExcerpt, GroundedAnswerContext

    async def verify():
        sent = []
        delays = []

        async def record(delay):
            delays.append(delay)

        control = RequestExecutionController(
            RequestPolicy(),
            max_attempts=5,
            outstanding=3,
            sleep=record,
            jitter=lambda: 1.0,
        )
        responses = iter(
            [
                httpx2.Response(503),
                reply(TAGS),
                httpx2.Response(500),
                reply(OK),
                reply(
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "{}"},
                            }
                        ]
                    }
                ),
            ]
        )

        def handle(request):
            sent.append(request.url.path)
            assert control.attempts == len(sent)
            return next(responses)

        settings = LLMSettings(_env_file=None)
        async with (
            make_embedding_http_client(
                EmbeddingSettings(_env_file=None),
                transport=httpx2.MockTransport(handle),
            ) as embeddings,
            make_llm_http_client(
                settings, transport=httpx2.MockTransport(handle)
            ) as generation,
        ):

            async def operation():
                await OllamaEmbeddingAdapter(
                    client=embeddings, execution=control
                ).embed(texts=("test",), purpose="query")
                assert control.outstanding == 1
                await OllamaGroundedAnswerGenerator(
                    settings=settings, client=generation, execution=control
                ).generate(
                    context=GroundedAnswerContext(
                        "question", (DocumentExcerpt(ID, "body"),)
                    )
                )

            with pytest.raises(ProviderBudgetExceeded):
                await control.run(operation)
        assert sent == ["/api/tags"] * 2 + ["/api/embed"] * 2 + ["/v1/chat/completions"]
        assert delays == [0.5, 1] and control.outstanding == 0
        assert embeddings.is_closed and generation.is_closed

    asyncio.run(verify())


@pytest.mark.parametrize(
    "level,error",
    [
        (None, ProviderProtocolError),
        (8, ProviderProtocolError),
        ("Q4_0", AnswerConfigurationInvalid),
    ],
)
def test_quantization_metadata(level, error):
    item = dict(MODEL, details={"quantization_level": level})
    batch = Batch(reply({"models": [item]}))
    with pytest.raises(error):
        asyncio.run(batch.run())
    assert [r.method for r in batch.sent] == ["GET"]


@pytest.mark.parametrize("outcome", ["cancel", "deadline", "complete"])
@pytest.mark.parametrize(
    "close_error", [None, httpx2.CloseError, OSError, "wrapped", "historical"]
)
def test_response_cleanup(outcome, close_error, caplog):
    caplog.set_level(logging.DEBUG)

    async def verify():
        started = asyncio.Event()

        class Stream(httpx2.AsyncByteStream):
            closes = 0

            async def __aiter__(self):
                yield json.dumps(OK).encode()
                if outcome != "complete":
                    started.set()
                    await asyncio.Future()

            async def aclose(self):
                self.closes += 1
                if close_error == "wrapped":
                    try:
                        raise OSError("private-cleanup")
                    except OSError as exc:
                        raise httpx2.CloseError("private-cleanup") from exc
                if close_error == "historical":
                    try:
                        raise asyncio.CancelledError
                    except asyncio.CancelledError as exc:
                        raise httpx2.CloseError("private-cleanup") from exc
                if close_error:
                    raise close_error("private-cleanup")

        stream = Stream()
        batch = Batch(reply(TAGS), httpx2.Response(200, stream=stream))
        task = asyncio.create_task(batch.run())
        if outcome != "complete":
            await asyncio.wait_for(started.wait(), 2)
            if outcome == "cancel":
                task.cancel()
            else:
                timer = batch.control._timer
                assert timer is not None
                timer.reschedule(asyncio.get_running_loop().time())
        if outcome == "complete" and close_error is None:
            assert await task == (tuple(V),)
        else:
            expected = {
                "complete": ProviderRequestFailed,
                "deadline": AnswerDeadlineExceeded,
                "cancel": asyncio.CancelledError,
            }[outcome]
            with pytest.raises(expected) as exc:
                await task
            assert "private-cleanup" not in str(exc.value) + caplog.text
        assert stream.closes == 1 and batch.client.is_closed
        assert [r.method for r in batch.sent] == ["GET", "POST"]
        assert batch.control.attempts == 2 and not batch.delays

    asyncio.run(verify())


@pytest.mark.parametrize("outcome", ["cancel", "deadline", "complete", "prior_cancel"])
@pytest.mark.parametrize("phase", ["send", "read"])
def test_mapped_network_cleanup(outcome, phase, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)

    async def verify():
        started = asyncio.Event()
        sends = []
        mapped = []
        closes = []

        async def fail_on_cleanup(request):
            try:
                if outcome in ("cancel", "deadline"):
                    started.set()
                    await asyncio.Future()
            finally:
                closes.append(request.method)
                raise httpcore2.NetworkError("private-cleanup")

        async def handle(pool, request):
            sends.append(request.method)
            if phase == "send":
                await fail_on_cleanup(request)

            async def body():
                yield b"{"
                await fail_on_cleanup(request)

            return httpcore2.Response(200, content=body())

        monkeypatch.setattr(
            httpcore2.AsyncConnectionPool, "handle_async_request", handle
        )

        # Observe both HTTPX2 mapping sites without replacing their implementation.
        from httpx2._transports import default

        original_mapping = default.map_httpcore_exceptions

        @contextmanager
        def observe_mapping():
            try:
                with original_mapping():
                    yield
            except httpx2.NetworkError as exc:
                mapped.append(type(exc.__cause__))
                raise

        monkeypatch.setattr(default, "map_httpcore_exceptions", observe_mapping)

        control = RequestExecutionController(
            RequestPolicy(), max_attempts=4, outstanding=2
        )
        async with make_embedding_http_client(
            EmbeddingSettings(_env_file=None),
            transport=httpx2.AsyncHTTPTransport(trust_env=False, retries=0),
        ) as client:
            port = OllamaEmbeddingAdapter(client=client, execution=control)

            async def run():
                if outcome == "prior_cancel":
                    task = asyncio.current_task()
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.sleep(0)
                    assert task.cancelling() == 1
                return await control.run(
                    lambda: port.embed(texts=("test",), purpose="query")
                )

            task = asyncio.create_task(run())
            if outcome in ("cancel", "deadline"):
                await asyncio.wait_for(started.wait(), 2)
                if outcome == "cancel":
                    task.cancel()
                else:
                    timer = control._timer
                    assert timer is not None
                    timer.reschedule(asyncio.get_running_loop().time())
            expected = {
                "cancel": asyncio.CancelledError,
                "deadline": AnswerDeadlineExceeded,
            }.get(outcome, ProviderRequestFailed)
            with pytest.raises(expected) as exc:
                await task
            assert "private-cleanup" not in str(exc.value) + caplog.text
        assert mapped == [httpcore2.NetworkError]
        assert sends == closes == [b"GET"]
        assert (
            client.is_closed
            and control.attempts == 1
            and control.transport_retries == 0
        )

    asyncio.run(verify())
