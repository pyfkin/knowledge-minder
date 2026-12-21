import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import httpx2
import pytest
from pydantic import ValidationError
from pydantic_settings import SettingsError

from app import index_documents
from app.database.indexes import (
    IndexIdentity,
    IndexingError,
    IndexRepository,
    IndexSource,
    IndexState,
)
from app.domain.chunking import Chunk, split_document
from app.domain.grounded_answers import (
    AnswerConfigurationInvalid,
    ProviderProtocolError,
    ProviderRequestFailed,
)
from app.domain.retrieval import ACTIVE_PROFILE as PROFILE
from app.domain.retrieval import content_hash
from app.services.indexing import index_document

ID = UUID(int=1)
VECTOR = (1.0,) + (0.0,) * 1023


@pytest.mark.parametrize(
    ("title", "source", "expected"),
    [
        (
            "  Guide\tA  ",
            "Intro\r\n\r\n# Main ###\r\ntext\r\n### Deep\r\nmore\r\n## Next\r\nlast",
            [
                ("Guide A", "Intro\r\n\r\n"),
                ("Guide A / Main", "# Main ###\r\ntext\r\n"),
                ("Guide A / Main / Deep", "### Deep\r\nmore\r\n"),
                ("Guide A / Main / Next", "## Next\r\nlast"),
            ],
        ),
        (
            "T",
            "# Outer\n~~~md\n# literal\n~~\n## still literal\n~~~~\n## Child\ntext",
            [
                (
                    "T / Outer",
                    "# Outer\n~~~md\n# literal\n~~\n## still literal\n~~~~\n",
                ),
                ("T / Outer / Child", "## Child\ntext"),
            ],
        ),
        ("T", "é" * 384 + "🙂", [("T", "é" * 384), ("T", "é" * 48 + "🙂")]),
        (
            "T",
            "a" * 700 + "\n\n" + "b" * 700 + "\n\nend",
            [
                ("T", "a" * 700 + "\n\n"),
                ("T", "a" * 61 + "\n\n" + "b" * 700 + "\n\nend"),
            ],
        ),
        (
            "T",
            "a" * 700 + "\n\n" + "b" * 20 + "\n\n" + "c" * 760,
            [
                ("T", "a" * 700 + "\n\n" + "b" * 20 + "\n\n"),
                ("T", "b" * 6 + "\n\n" + "c" * 760),
            ],
        ),
        ("a" * 126 + "界", "# H\nbody", [("a" * 126, "# H\nbody")]),
        (
            "é" * 64,
            "# A\r## ###\r```\r# literal",
            [("é" * 64, "# A\r"), ("é" * 64, "## ###\r```\r# literal")],
        ),
        (
            "T",
            "x" * 700 + "\n\n" + " " * 768 + "y",
            [("T", "x" * 700 + "\n\n"), ("T", "y")],
        ),
        (
            "T",
            "🙂" * 190 + "\n\n" + "Z" * 765,
            [("T", "🙂" * 190 + "\n\n"), ("T", "\n\n" + "Z" * 765)],
        ),
    ],
)
def test_golden_preprocessing(title, source, expected):
    chunks = split_document(title, source, PROFILE)
    assert chunks == tuple(Chunk(header, body) for header, body in expected)
    assert tuple(
        PROFILE.format_document(chunk.header, chunk.body) for chunk in chunks
    ) == tuple(header + "\n" + body for header, body in expected)


def test_limits_and_full_title_identity():
    source = "x" * (768 * 4096)
    chunks = split_document("T", source, PROFILE)
    assert chunks == (Chunk("T", "x" * 768),) * 4096
    with pytest.raises(ValueError, match="too_many_chunks"):
        split_document("T", source + "x", PROFILE)
    with pytest.raises(ValueError, match="no_chunks"):
        split_document("T", " \t\r\n", PROFILE)
    with pytest.raises(ValueError, match="unsupported_preprocessing"):
        split_document("T", "x", replace(PROFILE, chunking="unsupported"))
    title = "T" * 128
    content = content_hash("x")
    assert split_document(title, "x", PROFILE) == split_document(
        title + "x", "x", PROFILE
    )
    assert PROFILE.index_fingerprint(title, content) != PROFILE.index_fingerprint(
        title + "x", content
    )


def test_skip_requires_matching_identity_and_completeness():
    repo = Mock(spec=IndexRepository)
    digest = content_hash("body")
    identity = IndexIdentity(
        digest, PROFILE.profile_hash, PROFILE.index_fingerprint("T", digest)
    )
    repo.read.return_value = IndexSource("T", "body", IndexState(identity, 1, True))
    embed = AsyncMock()
    assert asyncio.run(index_document(ID, repo, Mock(embed=embed))) == "skipped"
    embed.assert_not_awaited()
    repo.publish.assert_not_awaited()


@pytest.mark.parametrize("failure", [None, "count", "norm", "provider", "cancel"])
def test_batches_and_failure_before_publication(failure):
    repo = Mock(spec=IndexRepository)
    source = "# A\n# B\n# C\n# D\n# E"
    repo.read.return_value = IndexSource("T", source, None)
    repo.publish.return_value = True
    calls = []
    vectors = tuple(
        (0.0,) * axis + (1.0,) + (0.0,) * (PROFILE.dimensions - axis - 1)
        for axis in range(5)
    )

    async def embed(*, texts, purpose):
        assert purpose == "document"
        calls.append(texts)
        if len(calls) == 1:
            return vectors[:4]
        if failure == "count":
            return ()
        if failure == "norm":
            return ((0.0,) * 1024,)
        if failure == "provider":
            raise ProviderRequestFailed("test")
        if failure == "cancel":
            raise asyncio.CancelledError
        return vectors[4:]

    run = index_document(ID, repo, Mock(embed=embed))
    if failure:
        expected = {
            "count": ProviderProtocolError,
            "norm": ProviderProtocolError,
            "provider": ProviderRequestFailed,
            "cancel": asyncio.CancelledError,
        }[failure]
        with pytest.raises(expected):
            asyncio.run(run)
        repo.publish.assert_not_awaited()
    else:
        assert asyncio.run(run) == "indexed"
        _, _, identity, chunks = repo.publish.call_args.args
        assert identity.content_hash == content_hash(source)
        expected_bodies = ("# A\n", "# B\n", "# C\n", "# D\n", "# E")
        assert [
            (chunk.header, chunk.body, chunk.content_hash, chunk.embedding)
            for chunk in chunks
        ] == [
            (f"T / {label}", body, content_hash(body), vector)
            for label, body, vector in zip(
                "ABCDE", expected_bodies, vectors, strict=True
            )
        ]
    assert calls == [
        tuple(f"T / {label}\n# {label}\n" for label in "ABCD"),
        ("T / E\n# E",),
    ]


@pytest.mark.parametrize(
    "args", [[], ["--document-id", "invalid"], ["--all", "--extra"]]
)
def test_cli_usage_is_safe(args, capsys):
    with pytest.raises(SystemExit) as error:
        index_documents.main(args)
    assert error.value.code == 2
    assert "invalid" not in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["empty", "all", "single"])
def test_cli_outcomes(monkeypatch, capsys, mode):
    repo = Mock(spec=IndexRepository)
    repo.document_ids.return_value = (
        () if mode == "empty" else (ID, UUID(int=2), UUID(int=3))
    )
    index = AsyncMock(
        side_effect=["skipped", IndexingError("document_changed"), "indexed"]
    )
    load = Mock(side_effect=AssertionError)
    monkeypatch.setattr(index_documents, "DatabaseSettings", Mock())
    monkeypatch.setattr(index_documents, "IndexRepository", Mock(return_value=repo))
    monkeypatch.setattr(index_documents, "index_document", index)
    monkeypatch.setattr(index_documents, "load_embedding_settings", load)
    args = ["--document-id", str(ID)] if mode == "single" else ["--all"]
    assert index_documents.main(args) == (1 if mode == "all" else 0)
    assert index.await_count == {"empty": 0, "all": 3, "single": 1}[mode]
    load.assert_not_called()
    output = capsys.readouterr()
    assert str(ID) not in output.out + output.err
    assert ("failed=1" in output.out) == (mode == "all")


@pytest.mark.parametrize("failure", ["model_unavailable", "model_mismatch", "settings"])
def test_cli_embedding_configuration_stops_before_second_read(
    monkeypatch, capsys, failure
):
    repo = Mock(spec=IndexRepository)
    repo.document_ids.return_value = (ID, UUID(int=2))
    repo.read.return_value = IndexSource("T", "body", None)
    requests = []

    def handler(request):
        requests.append(request.url.path)
        models = (
            []
            if failure == "model_unavailable"
            else [
                {
                    "name": PROFILE.model,
                    "digest": "private-provider-data",
                    "details": {"quantization_level": "Q8_0"},
                }
            ]
        )
        return httpx2.Response(200, json={"models": models})

    load = Mock()
    if failure == "settings":
        load.side_effect = AnswerConfigurationInvalid("private-settings-data")
        client = None
    else:
        client = httpx2.AsyncClient(
            base_url="http://127.0.0.1:11434", transport=httpx2.MockTransport(handler)
        )
    make_client = Mock(return_value=client)
    monkeypatch.setattr(index_documents, "DatabaseSettings", Mock())
    monkeypatch.setattr(index_documents, "IndexRepository", Mock(return_value=repo))
    monkeypatch.setattr(index_documents, "load_embedding_settings", load)
    monkeypatch.setattr(index_documents, "make_embedding_http_client", make_client)

    assert index_documents.main(["--all"]) == 1
    repo.read.assert_awaited_once_with(ID)
    repo.publish.assert_not_awaited()
    if client is None:
        make_client.assert_not_called()
        assert requests == []
    else:
        make_client.assert_called_once()
        assert requests == ["/api/tags"]
        assert client.is_closed
    output = capsys.readouterr()
    assert output.out == "indexed=0 skipped=0 failed=0\n"
    assert output.err == "invalid_embedding_configuration\n"


@pytest.mark.parametrize(
    "error",
    [
        ValidationError.from_exception_data(
            "DatabaseSettings",
            [{"type": "int_parsing", "loc": ("port",), "input": "private"}],
        ),
        SettingsError("private-settings-data"),
    ],
)
def test_cli_invalid_database_settings_report_zero_counts(monkeypatch, capsys, error):
    repository = Mock()
    load = Mock()
    monkeypatch.setattr(index_documents, "DatabaseSettings", Mock(side_effect=error))
    monkeypatch.setattr(index_documents, "IndexRepository", repository)
    monkeypatch.setattr(index_documents, "load_embedding_settings", load)

    assert index_documents.main(["--all"]) == 1
    repository.assert_not_called()
    load.assert_not_called()
    output = capsys.readouterr()
    assert output.out == "indexed=0 skipped=0 failed=0\n"
    assert output.err == "invalid_database_configuration\n"


def test_cli_batch_budgets_and_cancellation_close(monkeypatch):
    async def verify():
        entered = asyncio.Event()
        requests = []

        async def handler(request):
            requests.append(request.url.path)
            if request.url.path == "/api/tags":
                return httpx2.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": PROFILE.model,
                                "digest": PROFILE.digest,
                                "details": {"quantization_level": "Q8_0"},
                            }
                        ]
                    },
                )
            if len(requests) == 6:
                entered.set()
                await asyncio.Future()
            return httpx2.Response(
                200, json={"model": PROFILE.model, "embeddings": [VECTOR]}
            )

        client = httpx2.AsyncClient(
            base_url="http://127.0.0.1:11434", transport=httpx2.MockTransport(handler)
        )
        load = Mock()
        monkeypatch.setattr(index_documents, "load_embedding_settings", load)
        monkeypatch.setattr(
            index_documents, "make_embedding_http_client", Mock(return_value=client)
        )

        async def run():
            async with index_documents.AsyncExitStack() as resources:
                embedder = index_documents._LazyEmbedder(resources)
                for _ in range(3):
                    await embedder.embed(texts=("test",), purpose="document")

        async with asyncio.timeout(5):
            task = asyncio.create_task(run())
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert client.is_closed
        assert requests == ["/api/tags", "/api/embed"] * 3
        load.assert_called_once()

    asyncio.run(verify())
