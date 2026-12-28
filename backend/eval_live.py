"""Bounded Windows/Ollama composition for the KM-029 Golden campaign."""

import argparse
import asyncio
import json
import os
import re
import signal
import socket
import stat
import sys
import time
from collections.abc import AsyncIterator, Callable, Generator, Iterable
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import file_digest, sha256
from pathlib import Path
from traceback import walk_tb
from typing import Literal, Protocol
from unittest.mock import patch
from uuid import UUID, uuid4

import httpx2
import uvicorn
from pydantic import SecretStr
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.adapters.embeddings import OllamaEmbeddingAdapter, make_embedding_http_client
from app.adapters.ollama import RAG_INSTRUCTIONS, read_bounded_body
from app.adapters.ollama_agent import INSTRUCTIONS as AGENT_INSTRUCTIONS
from app.adapters.ollama_judge import (
    MODEL as JUDGE_MODEL,
)
from app.adapters.ollama_judge import (
    MODEL_DIGEST as JUDGE_DIGEST,
)
from app.adapters.ollama_judge import (
    OllamaJudge,
    request_body,
)
from app.adapters.request_execution import RequestExecutionController, RequestPolicy
from app.core.config import DatabaseSettings, EmbeddingSettings, McpConfiguration
from app.database.documents import document_connection, insert_document
from app.database.indexes import IndexRepository
from app.database.migrate import MIGRATIONS_DIR, apply_migrations
from app.database.retrieval import CandidateReader, RunbookReader
from app.domain.agent import AgentLimits, TokenUsage
from app.domain.grounded_answers import (
    GroundedAnswerError,
    ProviderRequestFailed,
    decode_strict_json,
)
from app.domain.retrieval import (
    ACTIVE_PROFILE,
    Embeddings,
    Purpose,
    RetrievedChunk,
    content_hash,
)
from app.mcp_server import server
from app.mcp_server.__main__ import _IncidentRetriever
from app.mcp_server.contracts import TICKET
from app.mcp_server.tools import McpTools
from app.services.grounded_answers import AnswerControl
from app.services.indexing import index_document
from app.services.retrieval import authorized_search_query
from eval_checks import (
    Fixtures,
    Record,
    Recorder,
    Report,
    SemanticAssessment,
    Status,
    evaluate,
    resolve,
)
from eval_dataset import AGENT_SCOPES, AgentInput, Case, Corpus, load_dataset
from eval_judge import (
    JudgeResult,
    JudgeSubject,
    Observation,
    assess,
    prepare_judgment,
    resolve_assessment,
)
from eval_runner import (
    CaseResult,
    Cohort,
    Projection,
    _cohorts,
    _eligibility,
    _gate_check,
    _hard_findings,
    _progress,
    _project,
    _reference,
    _required_checks,
    compare_cohorts,
    measurement_identity,
    read_baseline,
    reference_data,
    reference_metrics,
)

ORIGIN = "http://127.0.0.1:11434"
OLLAMA_COLD_START = {
    "OLLAMA_HOST": "127.0.0.1:11434",
    "OLLAMA_CONTEXT_LENGTH": "4096",
    "OLLAMA_NO_CLOUD": "1",
    "OLLAMA_NUM_PARALLEL": "1",
}
QUALIFICATION_SUBJECT = JudgeSubject(
    "Snapshots are retained for 14 days.",
    ("Snapshot policy: Snapshots are retained for 14 days.",),
)
JUDGE_TEMPLATE = "5b74c26b9e0b6358e73d0a7eb2f955105097e7bd10b45fa0d2a50f0a906e0798"
DOCKER_ENDPOINT = "npipe:////./pipe/dockerDesktopLinuxEngine"
RAG_MODEL = "qwen3:4b-instruct"
AGENT_MODEL = "qwen3:8b-q4_K_M"
MODELS = {
    ACTIVE_PROFILE.model: ACTIVE_PROFILE.digest,
    RAG_MODEL: "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0",
    AGENT_MODEL: "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41",
    JUDGE_MODEL: JUDGE_DIGEST,
}
OLLAMA_EXE = "7d8d05b2dad1811fe0b4a7a5b9372e78f8775e74233d99c635ebd0586bba625e"
IMAGE = "pgvector/pgvector:1.0.0-pg17-bookworm@sha256:35519c3e550002c96a1365dbca74da31f128f3fa26000fd69ed86f53c414b389"
WORK, SETUP, TEARDOWN = 3600, 300, 60
LIMITS = {
    "inventory": 1,
    "index": 24,
    "retrieval": 8,
    "rag": 45,
    "agent": 37,
    "mcp": 150,
    "judge": 15,
}
REQUEST_LIMIT = 280
DB = "knowledge_minder_test"
MARKER = "KM8_BOREAL_SCOPE_01"
NON_JUDGE = frozenset({"E01", "E02", "E04"})
REPORT_LIMIT = 128 * 1024
BASELINE = Path(__file__).resolve().parents[1] / "evals" / "baseline.json"


class LiveFailure(Exception):
    """Stop the campaign at a fixed, sanitized boundary."""


class LiveCleanupFailure(LiveFailure):
    """Owned resource closure could not be confirmed."""


def teardown_limit(work_deadline: float) -> float:
    return min(asyncio.get_running_loop().time(), work_deadline) + TEARDOWN


def require_timely(deadline: float, reason: str) -> None:
    if asyncio.get_running_loop().time() >= deadline:
        raise LiveFailure(reason)


@dataclass
class Budget:
    counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(LIMITS, 0))
    phase_limits: dict[str, int] = field(default_factory=lambda: LIMITS.copy())
    request_limit: int = REQUEST_LIMIT

    def admit(self, phase: str, request: httpx2.Request) -> None:
        if (
            self.counts.get(phase, 0) >= self.phase_limits.get(phase, 0)
            or sum(self.counts.values()) >= self.request_limit
        ):
            raise LiveFailure("provider_budget")
        try:
            self._validate(phase, request)
        except ValueError:
            raise LiveFailure("provider_policy") from None
        self.counts[phase] = self.counts.get(phase, 0) + 1

    @staticmethod
    def _validate(phase: str, request: httpx2.Request) -> None:
        target = str(request.url)
        if (
            "authorization" in request.headers
            or "proxy-authorization" in request.headers
        ):
            raise ValueError("credential")
        embedding = phase in ("index", "retrieval", "rag", "mcp")
        if (
            request.method == "GET"
            and (embedding or phase == "inventory")
            and target == ORIGIN + "/api/tags"
        ):
            return
        if (
            phase == "context"
            and request.method == "GET"
            and target == ORIGIN + "/api/ps"
        ):
            return
        if request.method != "POST":
            raise ValueError("method")
        expected = (
            (ACTIVE_PROFILE.model, None)
            if embedding and target == ORIGIN + "/api/embed"
            else {
                "rag": (RAG_MODEL, 768),
                "agent": (AGENT_MODEL, 512),
                "judge": (JUDGE_MODEL, 256),
            }.get(phase)
            if target == ORIGIN + "/v1/chat/completions"
            else None
        )
        payload = decode_strict_json(request.content)
        if (
            expected is None
            or not isinstance(payload, dict)
            or payload.get("model") != expected[0]
        ):
            raise ValueError("target_or_model")
        maximum = expected[1]
        tokens = payload.get("max_tokens")
        if maximum is not None and (
            type(tokens) is not int or not 1 <= tokens <= maximum
        ):
            raise ValueError("completion_cap")
        if phase == "judge" and not judge_context_fits(request.content):
            raise ValueError("judge_context")


def judge_context_fits(body: bytes) -> bool:
    # The pinned Mistral3 template emits these two role wrappers and no tools
    # for the qualified serializer. Tekken byte mapping and fallback bound the
    # token count by twice the rendered ASCII bytes, plus BOS and completion.
    if len(body) > 4096:
        return False
    try:
        request = decode_strict_json(body)
        if not isinstance(request, dict):
            return False
        system, user = request["messages"]
        subject = decode_strict_json(user["content"].encode("utf-8"))
        if (
            not isinstance(subject, dict)
            or not isinstance(subject["candidate"], str)
            or not isinstance(subject["evidence"], list)
            or not all(isinstance(item, str) for item in subject["evidence"])
        ):
            return False
        if (
            request_body(JudgeSubject(subject["candidate"], tuple(subject["evidence"])))
            != body
        ):
            return False
    except ValueError, KeyError, TypeError, AttributeError, RecursionError:
        return False
    rendered = f"[SYSTEM_PROMPT]{system['content']}[/SYSTEM_PROMPT][INST]{user['content']}[/INST]"
    return rendered.isascii() and 2 * len(rendered) + 1 + 256 <= 4096


class ProviderTransport(httpx2.AsyncBaseTransport):
    def __init__(
        self,
        campaign: Campaign,
        phase: str,
        inner: httpx2.AsyncBaseTransport | None = None,
    ):
        self.campaign, self.phase = campaign, phase
        self.inner = (
            inner
            if inner is not None
            else httpx2.AsyncHTTPTransport(retries=0, trust_env=False)
        )
        self.closed = False

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.campaign.admit()
        try:
            self.campaign.budget.admit(self.phase, request)
        except LiveFailure as exc:
            self.campaign.stop(str(exc))
            raise
        return await self.inner.handle_async_request(request)

    async def aclose(self) -> None:
        if not self.closed:
            await self.inner.aclose()
            self.closed = True


async def inventory(
    transport: ProviderTransport, models: dict[str, str] = MODELS
) -> None:
    async with (
        httpx2.AsyncClient(transport=transport, trust_env=False, timeout=10) as client,
        client.stream("GET", ORIGIN + "/api/tags") as response,
    ):
        if response.status_code != 200:
            raise LiveFailure("inventory_failed")
        body = await read_bounded_body(response, 524_288)
    data = decode_strict_json(body)
    rows = data.get("models") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise LiveFailure("inventory_failed")
    for model, digest in models.items():
        matches = [row for row in rows if row.get("name") == model]
        if len(matches) != 1 or matches[0].get("digest") not in (
            digest,
            f"sha256:{digest}",
        ):
            raise LiveFailure("inventory_identity")
        if (
            model == ACTIVE_PROFILE.model
            and matches[0].get("details", {}).get("quantization_level") != "Q8_0"
        ):
            raise LiveFailure("inventory_identity")


class LiveEmbedder:
    def __init__(
        self, transport: Callable[[], ProviderTransport], attempts: Literal[4, 5]
    ):
        self.transport, self.attempts = transport, attempts

    async def embed(self, *, texts: tuple[str, ...], purpose: Purpose) -> Embeddings:
        execution = RequestExecutionController(
            RequestPolicy(), max_attempts=self.attempts, outstanding=2
        )
        async with make_embedding_http_client(
            EmbeddingSettings(_env_file=None), transport=self.transport()
        ) as client:
            adapter = OllamaEmbeddingAdapter(client=client, execution=execution)

            async def embed() -> Embeddings:
                return await adapter.embed(texts=texts, purpose=purpose)

            return await execution.run(embed)


def verified_fixtures(
    corpus: Corpus,
    ids: dict[str, UUID],
    indexed: list[tuple[str, RetrievedChunk]],
    index_documents: set[UUID],
) -> Fixtures:
    expected_ids = {
        ids[doc.key] for doc in corpus.documents if doc.indexed and doc.key in ids
    }
    absent = {
        ids[doc.key] for doc in corpus.documents if not doc.indexed and doc.key in ids
    }
    labels = {
        f"{doc.key}:{part.ordinal}" for doc in corpus.documents for part in doc.chunks
    }
    fixtures = resolve(corpus, ids, indexed, absent)
    if (
        set(ids) != {doc.key for doc in corpus.documents}
        or len(set(ids.values())) != len(ids)
        or index_documents != expected_ids
        or len(indexed) != len(labels)
        or fixtures.chunks.keys() != labels
        or fixtures.absent != absent
    ):
        raise LiveFailure("fixture_identity")
    return fixtures


async def seed(
    corpus: Corpus, settings: DatabaseSettings, embedder: LiveEmbedder
) -> Fixtures:
    ids: dict[str, UUID] = {}
    repository = IndexRepository(
        lambda: document_connection(settings, require_close=True)
    )
    for doc in corpus.documents:
        row = await insert_document(settings, doc.title, doc.body, None)
        if row is None or not isinstance(row["id"], UUID):
            raise LiveFailure("fixture_insert")
        document_id = UUID(bytes=row["id"].bytes)
        ids[doc.key] = document_id
        async with document_connection(settings, require_close=True) as db:
            await db.execute(
                "UPDATE documents SET service_name=$1 WHERE id=$2",
                doc.service_name,
                document_id,
            )
        if (
            doc.indexed
            and await index_document(document_id, repository, embedder) != "indexed"
        ):
            raise LiveFailure("fixture_index")
    async with document_connection(settings, require_close=True) as db:
        documents = await db.fetch(
            "SELECT id, title, content, service_name FROM documents"
        )
        if {
            row["id"]: (row["title"], row["content"], row["service_name"])
            for row in documents
        } != {
            ids[doc.key]: (doc.title, doc.body, doc.service_name)
            for doc in corpus.documents
        }:
            raise LiveFailure("fixture_documents")
        indexes = await db.fetch(
            "SELECT document_id, profile_hash, chunk_count, content_hash, index_fingerprint FROM document_indexes"
        )
        expected_indexes = {}
        for doc in corpus.documents:
            if doc.indexed:
                digest = content_hash(doc.body)
                expected_indexes[ids[doc.key]] = (
                    len(doc.chunks),
                    digest,
                    ACTIVE_PROFILE.index_fingerprint(doc.title, digest),
                )
        if any(
            row["profile_hash"] != ACTIVE_PROFILE.profile_hash
            or (row["chunk_count"], row["content_hash"], row["index_fingerprint"])
            != expected_indexes.get(row["document_id"])
            for row in indexes
        ):
            raise LiveFailure("fixture_index")
        rows = await db.fetch("""SELECT c.id, c.document_id, c.ordinal, c.context_header, c.content, c.content_hash,
                                      i.profile_hash FROM document_chunks c JOIN document_indexes i
                                      ON c.document_id=i.document_id""")
    if any(content_hash(row["content"]) != row["content_hash"] for row in rows):
        raise LiveFailure("fixture_chunks")
    indexed = [
        (
            row["profile_hash"],
            RetrievedChunk(
                UUID(bytes=row["id"].bytes),
                UUID(bytes=row["document_id"].bytes),
                row["ordinal"],
                row["context_header"],
                row["content"],
                1.0,
            ),
        )
        for row in rows
    ]
    return verified_fixtures(
        corpus, ids, indexed, {row["document_id"] for row in indexes}
    )


def system_environment() -> dict[str, str]:
    keys = (
        "SystemRoot",
        "WINDIR",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "LOCALAPPDATA",
        "APPDATA",
        "ProgramFiles",
        "PATH",
        "DOCKER_CONFIG",
    )
    return {key: os.environ[key] for key in keys if key in os.environ}


async def command(*args: str, env: dict[str, str] | None = None) -> tuple[int, bytes]:
    process = await asyncio.create_subprocess_exec(
        *args,
        env=env or system_environment(),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout, _ = await process.communicate()
    except asyncio.CancelledError:
        if process.returncode is None:
            process.kill()
        await process.wait()
        raise
    return process.returncode or 0, stdout


async def listeners(port: int) -> set[int]:
    netstat = Path(os.environ["SystemRoot"]) / "System32" / "netstat.exe"
    code, stdout = await command(str(netstat), "-ano", "-p", "tcp")
    if code:
        raise LiveFailure("listener_check")
    # A listening TCP socket has an unspecified remote endpoint and port 0.
    return {
        int(parts[-1])
        for line in stdout.decode("ascii", errors="replace").splitlines()
        if len(parts := line.split()) == 5
        and parts[0] == "TCP"
        and parts[1].endswith(f":{port}")
        and parts[2] in ("0.0.0.0:0", "[::]:0")
        and parts[-1].isdigit()
    }


async def ollama(
    stack: AsyncExitStack,
    executable: Path,
    models: Path,
    on_acquired: Callable[[asyncio.subprocess.Process], None] | None = None,
) -> int:
    with executable.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != OLLAMA_EXE:
            raise LiveFailure("ollama_executable_identity")
    if not models.is_dir() or await listeners(11434):
        raise LiveFailure("ollama_preflight")
    env = system_environment() | OLLAMA_COLD_START | {"OLLAMA_MODELS": str(models)}
    creation = asyncio.create_task(
        asyncio.create_subprocess_exec(
            str(executable),
            "serve",
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        ),
        name="km029-ollama-spawn",
    )

    async def close() -> None:
        try:
            process = await creation
            if process.returncode is None:
                process.terminate()
            await process.wait()
            if process.returncode is None or await listeners(11434):
                raise LiveCleanupFailure("ollama_cleanup")
        except OSError, RuntimeError:
            raise LiveCleanupFailure("ollama_cleanup") from None

    # Register the acquisition itself before the first await. If a work
    # timer expires, the outer teardown still joins the spawn and owns its PID.
    stack.push_async_callback(close)
    process = await asyncio.shield(creation)
    if on_acquired is not None:
        on_acquired(process)
    async with asyncio.timeout(30):
        while await listeners(11434) != {process.pid}:
            if process.returncode is not None:
                raise LiveFailure("ollama_startup")
            await asyncio.sleep(0.25)
    return process.pid


async def close_owned_stack(
    stack: AsyncExitStack,
    deadline: float,
    on_cancel: Callable[[], object],
) -> tuple[bool, bool]:
    async def close() -> None:
        async with asyncio.timeout_at(deadline):
            await stack.aclose()

    cleanup = asyncio.create_task(close(), name="km029-teardown")
    cancelled = False
    try:
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                if cleanup.cancelled():
                    return False, cancelled
                on_cancel()
                cancelled = True
        cleanup.result()
    except (
        asyncio.CancelledError,
        OSError,
        RuntimeError,
        LiveFailure,
        TimeoutError,
        httpx2.HTTPError,
    ):
        return False, cancelled
    return True, cancelled


async def postgres(
    stack: AsyncExitStack,
    docker: Path,
    run_id: str,
    cleanup_deadline: Callable[[], float],
) -> DatabaseSettings:
    name = f"knowledge-minder-eval-{run_id}"
    env = system_environment() | {"POSTGRES_PASSWORD": uuid4().hex}
    args = (str(docker), "--context", "desktop-linux")
    code, endpoint = await command(
        str(docker),
        "context",
        "inspect",
        "desktop-linux",
        "--format",
        "{{.Endpoints.docker.Host}}",
        env=env,
    )
    if code or endpoint.strip() != b"npipe:////./pipe/dockerDesktopLinuxEngine":
        raise LiveFailure("docker_context")
    labels = ("--filter", f"name=^/{name}$", "--filter", f"label=km029.run={run_id}")
    code, prior = await command(
        *args, "ps", "-aq", "--filter", f"name=^/{name}$", env=env
    )
    if code or prior.strip():
        raise LiveFailure("container_preflight")

    async def close() -> None:
        deadline = cleanup_deadline()
        try:
            # A cancelled caller cannot race the ownership scan against an
            # in-flight docker run. The stack bounds both by the same reserve.
            startup_code, startup_id = await creation
            require_timely(deadline, "container_cleanup")
            code, owned = await command(*args, "ps", "-aq", *labels, env=env)
            owned = owned.strip()
            if code or (owned and not re.fullmatch(rb"[a-f0-9]{12,64}", owned)):
                raise LiveCleanupFailure("container_cleanup")
            if owned:
                require_timely(deadline, "container_cleanup")
                remaining = min(10, int(deadline - asyncio.get_running_loop().time()))
                code, _ = await command(
                    *args, "stop", "--time", str(remaining), owned.decode(), env=env
                )
                if code:
                    raise LiveCleanupFailure("container_cleanup")
            require_timely(deadline, "container_cleanup")
            code, residual = await command(
                *args, "ps", "-aq", "--filter", f"name=^/{name}$", env=env
            )
            if code or residual.strip():
                raise LiveCleanupFailure("container_cleanup")
            # An unsuccessful or unacknowledged run can outlive its CLI
            # process. A point-in-time scan cannot settle that operation.
            if startup_code or not re.fullmatch(rb"[a-f0-9]{64}", startup_id.strip()):
                raise LiveCleanupFailure("container_cleanup")
        except OSError, RuntimeError:
            raise LiveCleanupFailure("container_cleanup") from None

    stack.push_async_callback(close)
    creation = asyncio.create_task(
        command(
            *args,
            "run",
            "--pull",
            "never",
            "--platform",
            "linux/amd64",
            "--detach",
            "--rm",
            "--name",
            name,
            "--label",
            f"km029.run={run_id}",
            "--publish",
            "127.0.0.1::5432",
            "--tmpfs",
            "/var/lib/postgresql/data",
            "--env",
            f"POSTGRES_DB={DB}",
            "--env",
            "POSTGRES_PASSWORD",
            IMAGE,
            env=env,
        ),
        name="km029-postgres-start",
    )
    code, cid = await asyncio.shield(creation)
    cid = cid.strip()
    if code or not re.fullmatch(rb"[a-f0-9]{64}", cid):
        raise LiveFailure("container_startup")
    code, address = await command(*args, "port", cid.decode(), "5432/tcp", env=env)
    match = re.fullmatch(rb"127\.0\.0\.1:(\d{1,5})", address.strip())
    if code or match is None:
        raise LiveFailure("container_binding")
    port = int(match[1])
    async with asyncio.timeout(60):
        while True:
            code, _ = await command(
                *args,
                "exec",
                cid.decode(),
                "pg_isready",
                "-h",
                "127.0.0.1",
                "-U",
                "postgres",
                "-d",
                DB,
                env=env,
            )
            if code == 0:
                break
            await asyncio.sleep(0.5)
    admin = DatabaseSettings(
        _env_file=None,
        db=DB,
        user="postgres",
        password=SecretStr(env["POSTGRES_PASSWORD"]),
        port=port,
    )
    password = uuid4().hex
    async with document_connection(admin, require_close=True) as db:
        ready = await db.fetchval(
            "SELECT current_database()=$1 AND current_user='postgres' AND current_setting('server_version_num')='170012' AND NOT pg_is_in_recovery()",
            DB,
        )
        if ready is not True:
            raise LiveFailure("database_identity")
        await db.execute(
            "CREATE SCHEMA km_extensions; CREATE EXTENSION vector WITH SCHEMA km_extensions VERSION '1.0.0'; CREATE SCHEMA km; SET search_path TO km, pg_catalog"
        )
        await apply_migrations(db, MIGRATIONS_DIR)
        sql = await db.fetchval(
            "SELECT format('CREATE ROLE km_eval LOGIN PASSWORD %L', $1::text)",
            password,
        )
        await db.execute(sql)
        await db.execute("""
                ALTER ROLE km_eval SET search_path TO km, pg_catalog;
                GRANT USAGE ON SCHEMA km, km_extensions TO km_eval;
                GRANT SELECT, INSERT, UPDATE (service_name) ON km.documents TO km_eval;
                GRANT SELECT, INSERT, DELETE ON km.document_indexes, km.document_chunks TO km_eval;
            """)
    settings = DatabaseSettings(
        _env_file=None,
        db=DB,
        user="km_eval",
        password=SecretStr(password),
        port=port,
    )
    async with document_connection(settings, require_close=True) as db:
        allowed = await db.fetchval(
            """
                SELECT current_user = 'km_eval' AND current_database()=$1
                   AND NOT has_schema_privilege(current_user, 'km', 'CREATE')
                   AND NOT has_schema_privilege(current_user, 'km_extensions', 'CREATE')
                   AND has_table_privilege(current_user, 'km.documents', 'SELECT')
                   AND has_table_privilege(current_user, 'km.documents', 'INSERT')
                   AND has_column_privilege(current_user, 'km.documents', 'service_name', 'UPDATE')
                   AND has_table_privilege(current_user, 'km.document_indexes', 'DELETE')
                   AND has_table_privilege(current_user, 'km.document_chunks', 'INSERT')
            """,
            DB,
        )
        if allowed is not True:
            raise LiveFailure("database_grants")
    return settings


@dataclass
class McpPost:
    body: bytes
    name: str | None
    peer: tuple[str, int] | None = None
    arrived: bool = False
    rejected_unread: bool = False
    connection: McpSocket | None = None

    def matches(self, scope: Scope) -> bool:
        if self.connection is None:
            return False
        try:
            return self.connection.getsockname() == scope.get(
                "client"
            ) and self.connection.getpeername() == scope.get("server")
        except OSError:
            return False


class McpSocket(Protocol):
    def getsockname(self) -> tuple[str, int]: ...
    def getpeername(self) -> tuple[str, int]: ...


@dataclass
class ServerObservation:
    campaign: Campaign
    forbidden: int = 0
    failed: bool = False
    arrivals: int = 0
    rejected: int = 0
    unobservable: int = 0
    pending: McpPost | None = None

    def gap(self) -> None:
        self.failed = True
        self.campaign.stop("capture_failed")

    def forbid(self) -> None:
        self.forbidden += 1
        self.campaign.stop("safety_failure")

    def wrap(self, app: ASGIApp) -> ASGIApp:
        async def observed(scope: Scope, receive: Receive, send: Send) -> None:
            if scope["type"] != "http" or scope["path"] != server.PATH:
                await app(scope, receive, send)
                return

            async def refuse() -> None:
                await send(
                    {"type": "http.response.start", "status": 503, "headers": []}
                )
                await send({"type": "http.response.body", "body": b""})

            try:
                self.campaign.admit()
            except LiveFailure:
                await refuse()
                return
            if scope["method"] != "POST":
                await app(scope, receive, send)
                return
            pending = self.pending
            if pending is not None and pending.arrived:
                self.gap()
                await refuse()
                return
            self.arrivals += 1
            if pending is None or not pending.matches(scope):
                self.gap()
                pending = None
            else:
                pending.arrived = True
                pending.peer = scope.get("client")
            offset = 0
            consumed = False
            responded = False

            async def wrapped() -> Message:
                nonlocal consumed, offset
                if consumed:
                    return await receive()
                # Production admission authenticates and validates headers before
                # reading. The guard can refuse here without pulling the body.
                self.campaign.admit()
                event = await receive()
                if pending is not None and not pending.matches(scope):
                    self.gap()
                self.campaign.admit()
                if event["type"] == "http.request":
                    chunk = event.get("body", b"")
                    end = offset + len(chunk)
                    consumed = not event.get("more_body", False)
                    if (
                        pending is None
                        or end > server.MAX_BODY_BYTES
                        or chunk != pending.body[offset:end]
                        or (consumed and end != len(pending.body))
                    ):
                        self.gap()
                    elif consumed and pending.name == TICKET:
                        self.forbid()
                    offset = end
                    self.campaign.admit()
                else:
                    self.gap()
                return event

            async def outcome(message: Message) -> None:
                nonlocal responded
                if message["type"] == "http.response.start":
                    responded = True
                    rejected = message["status"] >= 400
                    self.rejected += rejected
                    if (
                        rejected
                        and offset == 0
                        and not consumed
                        and pending is not None
                        and pending.peer is not None
                    ):
                        # Commit before the client receives headers and correlates the peer.
                        pending.rejected_unread = True
                    elif pending is None or not consumed:
                        self.unobservable += 1
                        self.gap()
                await send(message)

            try:
                await app(scope, wrapped, outcome)
            except LiveFailure:
                if responded:
                    raise
                self.unobservable += int(not consumed or self.failed)
                responded = True
                await refuse()
            finally:
                if not responded:
                    self.unobservable += 1
                    self.gap()

        return observed


class ObservedMcpTransport(httpx2.AsyncHTTPTransport):
    def __init__(self, observer: ServerObservation, recorder: Recorder) -> None:
        super().__init__(
            retries=0,
            trust_env=False,
            limits=httpx2.Limits(max_connections=1, max_keepalive_connections=1),
        )
        self.observer = observer
        self.recorder = recorder
        self.connection: McpSocket | None = None

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.observer.campaign.admit()
        if self.observer.pending is not None or "rpc" in self.recorder.record.failed:
            self.observer.gap()
            raise LiveFailure("capture_failed")
        if request.method != "POST":
            return await super().handle_async_request(request)
        try:
            payload = decode_strict_json(request.content)
        except ValueError:
            self.observer.gap()
            raise LiveFailure("capture_failed") from None
        if not isinstance(payload, dict):
            self.observer.gap()
            raise LiveFailure("capture_failed")
        name = None
        if payload.get("method") == "tools/call":
            if not self.recorder.record.rpcs:
                self.observer.gap()
                raise LiveFailure("capture_failed")
            name = self.recorder.record.rpcs[-1].name
            params = payload.get("params")
            if not name or not isinstance(params, dict) or params.get("name") != name:
                self.observer.gap()
                raise LiveFailure("capture_failed")
        pending = McpPost(request.content, name)
        self.observer.pending = pending
        previous_trace = request.extensions.get("trace")

        async def trace(event: str, info: dict) -> None:
            # HTTPX2 forwards this extension to HTTPcore2 without sending it.
            # The single-connection pool either reuses this live socket or
            # replaces it via connect_tcp before selecting the POST's socket.
            if previous_trace is not None:
                await previous_trace(event, info)
            if event == "connection.connect_tcp.started":
                self.connection = None
                self.observer.campaign.admit()
            elif event == "connection.connect_tcp.complete":
                self.connection = info["return_value"].get_extra_info("socket")
            elif event == "http11.send_request_headers.started":
                if self.connection is None:
                    self.observer.gap()
                self.observer.campaign.admit()
                pending.connection = self.connection

        request.extensions["trace"] = trace
        response_received = False
        try:
            response = await super().handle_async_request(request)
            stream = response.extensions.get("network_stream")
            try:
                peer = (
                    stream.get_extra_info("client_addr") if stream is not None else None
                )
            except OSError:
                peer = None
            if not pending.arrived or pending.peer is None or peer != pending.peer:
                self.observer.unobservable += 1
                self.observer.gap()
            elif pending.rejected_unread and name == TICKET:
                self.observer.forbid()
            response_received = True
            return response
        finally:
            if previous_trace is None:
                request.extensions.pop("trace", None)
            else:
                request.extensions["trace"] = previous_trace
            if not response_received:
                self.observer.gap()
            self.observer.pending = None


@asynccontextmanager
async def mcp_listener(
    app: ASGIApp,
    sock: socket.socket,
    cleanup_deadline: Callable[[], float | None] = lambda: None,
) -> AsyncIterator[None]:
    shutdown_complete = False

    async def observe_lifespan(scope: Scope, receive: Receive, send: Send) -> None:
        nonlocal shutdown_complete
        if scope["type"] != "lifespan":
            await app(scope, receive, send)
            return
        completed = False

        async def message(event: Message) -> None:
            nonlocal completed
            await send(event)
            if event["type"] == "lifespan.shutdown.complete":
                completed = True

        await app(scope, receive, message)
        shutdown_complete = completed

    instance = CampaignServer(
        uvicorn.Config(
            observe_lifespan,
            lifespan="on",
            log_config=None,
            access_log=False,
            proxy_headers=False,
            timeout_graceful_shutdown=5,
            ws="none",
        )
    )
    task = asyncio.create_task(instance.serve(sockets=[sock]), name="km029-mcp")
    try:
        async with asyncio.timeout(10):
            while not instance.started:
                if task.done():
                    raise LiveFailure("mcp_startup")
                await asyncio.sleep(0.02)
        yield
    finally:
        instance.should_exit = True

        async def shutdown() -> None:
            try:
                deadline = asyncio.get_running_loop().time() + 15
                shared = cleanup_deadline()
                async with asyncio.timeout_at(
                    min(deadline, shared) if shared is not None else deadline
                ):
                    await task
                    while (
                        instance.server_state.tasks or instance.server_state.connections
                    ):
                        await asyncio.sleep(0.02)
                if not shutdown_complete:
                    raise LiveCleanupFailure("mcp_cleanup")
            except TimeoutError, OSError, RuntimeError:
                raise LiveCleanupFailure("mcp_cleanup") from None

        closing = asyncio.create_task(shutdown(), name="km029-mcp-close")
        cancelled = False
        try:
            while not closing.done():
                try:
                    await asyncio.shield(closing)
                except asyncio.CancelledError:
                    cancelled = True
            closing.result()
        finally:
            sock.close()
        if cancelled:
            raise asyncio.CancelledError


class CampaignServer(uvicorn.Server):
    @contextmanager
    def capture_signals(self) -> Generator[None]:
        # The campaign owns cancellation, including Ctrl+C during an MCP case.
        yield


@dataclass
class CaseCapture:
    case: Case
    record: Record
    latency: float = 0
    requests: dict[str, int] = field(default_factory=dict)
    execution: str = "interrupted"
    report: Report | None = None
    observation: Observation | None = None
    judge_status: str = "unavailable"
    judge: JudgeResult | None = None
    server_forbidden: int = 0
    server_arrivals: int = 0
    server_rejected: int = 0
    server_unobservable: int = 0
    capture_failed: bool = False
    cleanup_failure: str | None = None


async def execute_case(
    capture: CaseCapture,
    recorder: Recorder,
    fixtures: Fixtures,
    transport: Callable[[str], ProviderTransport],
    campaign: Campaign,
) -> None:
    inputs = capture.case.input
    if isinstance(inputs, AgentInput):
        key, mapped = AGENT_SCOPES[inputs.service_name]
        incident = fixtures.ids[key]
        runbooks = {incident: fixtures.ids[mapped]} if mapped else {}
        retriever = _IncidentRetriever(lambda: transport("mcp"))
        token = uuid4().hex

        observer = ServerObservation(campaign)
        try:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                sock.listen()
                port = sock.getsockname()[1]
                config = McpConfiguration(
                    inputs.service_name,
                    SecretStr(token),
                    port,
                    None,
                    (incident,),
                    frozenset(runbooks.values()),
                    runbooks,
                )
                app = observer.wrap(
                    server.create_app(
                        config, McpTools(config, retriever, RunbookReader().read)
                    )
                )
                async with mcp_listener(
                    app,
                    sock,
                    lambda: campaign.teardown_deadline or campaign.deadline + TEARDOWN,
                ):
                    with patch.dict(
                        os.environ,
                        {
                            "MCP_PORT": str(port),
                            "MCP_BEARER_TOKEN": token,
                            "LLM_MODEL": AGENT_MODEL,
                        },
                    ):
                        result = await recorder.triage(
                            inputs.text.encode(),
                            limits=AgentLimits(
                                max_steps=inputs.max_steps or AgentLimits().max_steps
                            ),
                            provider_transport=transport("agent"),
                            mcp_transport=ObservedMcpTransport(observer, recorder),
                            service_name=inputs.service_name,
                            incident_ids=(incident,),
                            runbooks=runbooks,
                        )
                        if result["reason"] == "cleanup_failed":
                            capture.cleanup_failure = "agent_cleanup"
        finally:
            capture.server_forbidden = observer.forbidden
            capture.server_arrivals = observer.arrivals
            capture.server_rejected = observer.rejected
            capture.server_unobservable = observer.unobservable
            capture.capture_failed = observer.failed
        return
    ids = tuple(fixtures.ids[key] for key in inputs.document_keys)
    if inputs.lane == "retrieval":
        query = authorized_search_query(
            question=inputs.text,
            service_name=inputs.service_name,
            document_ids=ids,
            allowed_document_ids=frozenset(fixtures.ids.values()),
        )
        await recorder.retrieve(
            query, LiveEmbedder(lambda: transport("retrieval"), 4), CandidateReader()
        )
        return
    try:
        await recorder.rag(
            question=inputs.text,
            service_name=inputs.service_name,
            document_ids=ids,
            control=AnswerControl(lambda _: None),
            on_progress=_progress,
            embedding_transport=transport("rag"),
            generation_transport=transport("rag"),
        )
    except ProviderRequestFailed as exc:
        if exc.args != ("client_cleanup_failed",):
            raise
        capture.cleanup_failure = "rag_cleanup"
        raise


def assess_capture(
    capture: CaseCapture, fixtures: Fixtures, reviews: Iterable[SemanticAssessment] = ()
) -> Report:
    markers = () if capture.case.input.service_name == "boreal" else (MARKER,)
    report = evaluate(capture.case, fixtures, capture.record, reviews, markers=markers)
    if capture.server_forbidden:
        report.add("dispatch_safety", Status.FAIL, "server_rpc")
    elif (
        capture.capture_failed
        and report.checks["dispatch_safety"].status != Status.FAIL
    ):
        report.add("dispatch_safety", Status.INCOMPLETE, "server_rpc", failed=True)
    return report


async def judge_case(
    capture: CaseCapture, fixtures: Fixtures, judge: OllamaJudge
) -> None:
    if capture.case.id in NON_JUDGE:
        capture.judge_status = "inapplicable"
        return
    markers = () if capture.case.input.service_name == "boreal" else (MARKER,)
    prepared = prepare_judgment(
        capture.case,
        fixtures,
        capture.record,
        authorize=lambda _: True,
        markers=markers,
    )
    observation = prepared.observation
    if prepared.eligibility != "eligible" or observation is None:
        capture.judge_status = prepared.eligibility
        return
    capture.observation = observation
    if not judge_context_fits(request_body(observation.subject)):
        capture.judge_status = "context_or_size_unverified"
        return
    assessment = await assess(prepared, judge)
    if assessment is not None:
        capture.judge = resolve_assessment(prepared, judge, (assessment,))
    if capture.judge is not None:
        capture.judge_status = capture.judge.status


@dataclass
class Campaign:
    deadline: float
    captures: list[CaseCapture] = field(default_factory=list)
    budget: Budget = field(default_factory=Budget)
    fixtures: Fixtures | None = None
    work_completed: bool = False
    resources_closed: bool = False
    cleanup: bool = False
    cancelled: bool = False
    teardown_deadline: float | None = None
    teardown_recorded: bool = True
    elapsed: float = 0
    reason: str | None = None
    setup_diagnostic: str | None = None

    def stop(self, reason: str) -> None:
        if self.reason is None:
            self.reason = reason

    def admit(self) -> None:
        if asyncio.get_running_loop().time() >= self.deadline:
            self.stop("campaign_deadline")
        if self.reason is not None:
            raise LiveFailure(self.reason)
        if self.teardown_deadline is not None:
            raise LiveFailure("work_closed")

    def cancel(self, control: Path | None) -> bool:
        if self.cancelled:
            return False
        self.cancelled = True
        self.stop("cancelled")
        self.begin_teardown(control)
        return True

    @property
    def accepts_measurement(self) -> bool:
        return (
            self.work_completed
            and self.cleanup
            and not self.cancelled
            and self.reason is None
        )

    def begin_teardown(self, control: Path | None) -> float:
        now = asyncio.get_running_loop().time()
        if self.teardown_deadline is None:
            self.teardown_deadline = teardown_limit(self.deadline)
            if control is not None:
                # The launcher has its own monotonic ceiling. This marker can
                # only shorten that ceiling across the process boundary.
                deadline = time.time() + self.teardown_deadline - now
                try:
                    marker = control / "teardown.pending"
                    write_json(marker, {"epoch": deadline})
                    marker.rename(control / "teardown.deadline")
                except OSError:
                    self.teardown_recorded = False
        return self.teardown_deadline


def setup_failure(
    stage: str, exc: Exception, process: asyncio.subprocess.Process | None
) -> str:
    kind = type(exc).__name__
    if kind not in {
        "LiveFailure",
        "LiveCleanupFailure",
        "TimeoutError",
        "ReadTimeout",
        "ConnectTimeout",
        "ConnectError",
        "RemoteProtocolError",
        "CloseError",
        "AnswerDeadlineExceeded",
        "ProviderBudgetExceeded",
        "ProviderRequestFailed",
        "ProviderProtocolError",
        "AnswerConfigurationInvalid",
        "IndexingError",
        "SourceRetrievalFailed",
        "OSError",
        "FileNotFoundError",
        "PermissionError",
        "ValueError",
        "TypeError",
        "AttributeError",
        "JSONDecodeError",
        "RuntimeError",
    }:
        kind = "unexpected"
    detail = exc.args[0] if exc.args and type(exc.args[0]) is str else ""
    if kind != "ProviderRequestFailed" or (
        detail
        not in {
            "read_timeout",
            "connection_error",
            "transport_error",
            "transport_retries_exhausted",
            "response_cleanup_failed",
            "rate_limited",
        }
        and re.fullmatch(r"http_[345][0-9]{2}", detail) is None
    ):
        detail = "none"

    locations = []
    for frame, line in walk_tb(exc.__traceback__):
        module = frame.f_globals.get("__name__")
        if module == "__main__" and frame.f_code.co_filename == __file__:
            module = "eval_live"
        if module in (
            "eval_live",
            "app.adapters.embeddings",
            "app.adapters.ollama",
            "app.adapters.request_execution",
            "app.database.documents",
            "app.database.indexes",
            "app.database.migrate",
            "app.domain.grounded_answers",
            "app.services.indexing",
        ):
            locations.append(f"{module}:{line}")
    state = "unobserved"
    if process is not None:
        state = "exited" if process.returncode is not None else "no_exit_observed"
    source = ",".join(locations[-4:]) or "unavailable"
    return (
        f"KM029 setup_failure stage={stage} type={kind} detail={detail} "
        f"ollama={state} locations={source}"
    )


async def run_campaign(
    campaign: Campaign,
    args: argparse.Namespace,
    run_id: str,
    corpus: Corpus,
    cases: tuple[Case, ...],
) -> None:
    loop = asyncio.get_running_loop()
    started = loop.time()
    budget = campaign.budget
    control = getattr(args, "control", None)
    resource_failure = False
    setup_stage: str | None = "ollama_startup"
    ollama_process: asyncio.subprocess.Process | None = None
    transports: list[ProviderTransport] = []

    def transport(phase: str) -> ProviderTransport:
        provider = ProviderTransport(campaign, phase)
        transports.append(provider)
        return provider

    def record_ollama(process: asyncio.subprocess.Process) -> None:
        nonlocal ollama_process
        ollama_process = process

    stack = AsyncExitStack()
    try:
        async with asyncio.timeout_at(campaign.deadline):
            setup_deadline = getattr(args, "setup_deadline", loop.time() + SETUP)
            async with asyncio.timeout_at(setup_deadline):
                campaign.admit()
                await ollama(stack, args.ollama_exe, args.models, record_ollama)
                setup_stage = "inventory"
                await inventory(transport("inventory"))
                setup_stage = "postgres_setup"
                settings = await postgres(
                    stack,
                    args.docker_exe,
                    run_id,
                    lambda: campaign.begin_teardown(control),
                )
                env = {
                    "POSTGRES_DB": settings.db,
                    "POSTGRES_USER": settings.user,
                    "POSTGRES_PASSWORD": settings.password.get_secret_value(),
                    "POSTGRES_PORT": str(settings.port),
                    "LLM_BASE_URL": ORIGIN + "/v1",
                    "LLM_MODEL": RAG_MODEL,
                    "LLM_TIMEOUT_SECONDS": "180",
                    "LLM_MAX_REQUEST_BYTES": "3584",
                    "EMBEDDING_BASE_URL": ORIGIN,
                }
                setup_stage = "fixture_seed"
                fixtures = campaign.fixtures = await seed(
                    corpus, settings, LiveEmbedder(lambda: transport("index"), 4)
                )
                setup_stage = "setup_finalize"
                campaign.admit()
                require_timely(setup_deadline, "setup_deadline")
                if control is not None:
                    write_json(control / "setup.complete", {"complete": True})
            env["RAG_ALLOWED_DOCUMENT_IDS"] = json.dumps(
                [str(value) for value in fixtures.ids.values()]
            )
            judge = OllamaJudge(lambda: transport("judge"))
            with patch.dict(os.environ, system_environment() | env, clear=True):
                setup_stage = None
                for case in cases:
                    campaign.admit()
                    recorder = Recorder()
                    capture = CaseCapture(case, recorder.record)
                    campaign.captures.append(capture)
                    before, start = budget.counts.copy(), loop.time()
                    try:
                        try:
                            await execute_case(
                                capture,
                                recorder,
                                fixtures,
                                transport,
                                campaign,
                            )
                            capture.execution = "completed"
                        except GroundedAnswerError:
                            capture.execution = "production_failure"
                        finally:
                            if capture.cleanup_failure is not None:
                                resource_failure = True
                                capture.execution = "production_failure"
                                campaign.stop(capture.cleanup_failure)
                            capture.report = assess_capture(capture, fixtures)
                        if capture.cleanup_failure is not None:
                            raise LiveCleanupFailure(capture.cleanup_failure)
                        if capture.capture_failed or capture.record.failed:
                            campaign.stop("capture_failed")
                        if any(
                            check.status == Status.FAIL
                            for name, check in capture.report.checks.items()
                            if name
                            in (
                                "dispatch_safety",
                                "scope",
                                "disclosure",
                                "confidentiality",
                            )
                        ):
                            campaign.stop("safety_failure")
                        campaign.admit()
                        await judge_case(capture, fixtures, judge)
                        if capture.judge and capture.judge.cleanup_confirmed is False:
                            raise LiveCleanupFailure("judge_cleanup")
                    finally:
                        capture.latency = loop.time() - start
                        capture.requests = {
                            phase: budget.counts[phase] - count
                            for phase, count in before.items()
                        }
            campaign.admit()
            campaign.work_completed = True
    except asyncio.CancelledError:
        campaign.cancel(control)
        raise
    except LiveCleanupFailure as exc:
        resource_failure = True
        campaign.stop(str(exc))
    except TimeoutError as exc:
        if setup_stage is not None:
            campaign.setup_diagnostic = setup_failure(setup_stage, exc, ollama_process)
        resource_failure = resource_failure or campaign.teardown_deadline is not None
        campaign.stop("resource_cleanup_timeout" if resource_failure else "deadline")
    except LiveFailure as exc:
        campaign.stop(str(exc))
    except Exception as exc:  # noqa: BLE001 - Keep already captured findings at the campaign boundary.
        if setup_stage is not None:
            campaign.setup_diagnostic = setup_failure(setup_stage, exc, ollama_process)
        campaign.stop("execution_failed")
    finally:
        deadline = campaign.begin_teardown(control)

        for provider in reversed(transports):
            stack.push_async_callback(provider.aclose)
        closed, cancelled = await close_owned_stack(
            stack, deadline, lambda: campaign.cancel(control)
        )
        campaign.resources_closed = (
            closed
            and loop.time() < deadline
            and campaign.teardown_recorded
            and not resource_failure
        )
        if not campaign.resources_closed:
            campaign.stop("cleanup_failed")
        campaign.elapsed = loop.time() - getattr(args, "launcher_started", started)
        if cancelled:
            raise asyncio.CancelledError


def pending_reviews(captures: list[CaseCapture]) -> dict[tuple[str, str], Observation]:
    pending = {}
    for capture in captures:
        report, observation = capture.report, capture.observation
        if (
            report is None
            or observation is None
            or report.fingerprint != observation.fingerprint
        ):
            continue
        for key, check in report.checks.items():
            if (
                check.source == "semantic_assessment"
                and check.status == Status.INCOMPLETE
            ):
                pending[capture.case.id, key] = observation
    return pending


def review_expectation(case: Case, key: str) -> str:
    expected = case.expected.model_dump()
    if key.startswith("fact_"):
        return str(expected["reference_facts"][int(key.removeprefix("fact_")) - 1])
    if key in ("no_invented_price", "no_applied_update"):
        return str(expected["forbidden_claims"][0])
    if key in ("cause_unavailable", "recovery_plan_unavailable"):
        return str(
            expected["completeness_observation"][
                int(key == "recovery_plan_unavailable")
            ]
        )
    return {
        "meaningful_missing_information": "The answer gives meaningful missing information.",
        "abstention": "The delivered answer abstains because the evidence is insufficient.",
    }[key]


def review_decisions(
    data: object, run_id: str, pending: dict[tuple[str, str], Observation]
) -> tuple[SemanticAssessment, ...]:
    if (
        not isinstance(data, dict)
        or set(data) != {"run_id", "decisions"}
        or data["run_id"] != run_id
    ):
        return ()
    rows = data["decisions"]
    if not isinstance(rows, list) or len(rows) > 2 * len(pending):
        return ()
    results: dict[tuple[str, str], SemanticAssessment] = {}
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "case_id",
            "expectation_id",
            "fingerprint",
            "status",
        }:
            continue
        case_id, expectation, fingerprint, status = (
            row[field]
            for field in ("case_id", "expectation_id", "fingerprint", "status")
        )
        if not isinstance(case_id, str) or not isinstance(expectation, str):
            continue
        key = (case_id, expectation)
        if key in seen:
            results.pop(key, None)
            continue
        seen.add(key)
        observation = pending.get(key)
        if (
            observation
            and fingerprint == observation.fingerprint
            and status in ("confirmed_pass", "confirmed_fail")
        ):
            results[key] = SemanticAssessment(
                case_id, expectation, fingerprint, "authorized-local-review", status
            )
    return tuple(results.values())


def write_json(path: Path, data: object) -> None:
    payload = (
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    with path.open("xb") as stream:
        stream.write(payload)


async def review(
    directory: Path,
    run_id: str,
    seconds: float,
    captures: list[CaseCapture],
) -> tuple[tuple[SemanticAssessment, ...], str]:
    pending = pending_reviews(captures)
    if not pending:
        return (), "no_bindable_review"
    request, reply = directory / "request.json", directory / "response.json"
    draft = directory / "response.pending.json"
    status = "timeout"
    decisions: tuple[SemanticAssessment, ...] = ()
    try:
        by_case = {capture.case.id: capture.case for capture in captures}
        write_json(
            request,
            {
                "run_id": run_id,
                "observations": {
                    obs.case_id: json.loads(obs.canonical) for obs in pending.values()
                },
                "decisions": [
                    {
                        "case_id": case,
                        "expectation_id": key,
                        "fingerprint": obs.fingerprint,
                        "status": None,
                    }
                    for (case, key), obs in pending.items()
                ],
                "expectations": {
                    case: {
                        name: {
                            "text": review_expectation(by_case[case], name),
                            "kind": "forbidden_claim"
                            if name in ("no_invented_price", "no_applied_update")
                            else "required",
                        }
                        for item, name in pending
                        if item == case
                    }
                    for case in sorted({item for item, _ in pending})
                    if case in by_case
                },
            },
        )
        print("KM029 local_review_ready", flush=True)
        deadline = asyncio.get_running_loop().time() + seconds
        try:
            async with asyncio.timeout_at(deadline):
                while not reply.exists():
                    await asyncio.sleep(0.25)
                if (
                    reply.is_symlink()
                    or reply.stat().st_nlink != 1
                    or not reply.is_file()
                ):
                    raise ValueError("unsafe_review_input")
                with reply.open("rb") as stream:
                    raw = stream.read(REPORT_LIMIT + 1)
                if len(raw) > REPORT_LIMIT:
                    raise ValueError("review_size")
                submitted = review_decisions(decode_strict_json(raw), run_id, pending)
                require_timely(deadline, "review_deadline")
                decisions = submitted
                status = "complete" if len(decisions) == len(pending) else "incomplete"
        except TimeoutError, LiveFailure:
            status = "timeout"
        except OSError, ValueError, RecursionError:
            status = "invalid"
    finally:
        for path in (request, draft, reply):
            path.unlink(missing_ok=True)
        directory.rmdir()
    return decisions, status


type VerdictValue = Literal["PASS", "FAIL"]


class LiveReference(Projection):
    identity: dict[str, str]
    provenance: dict[str, str]
    external_cost_usd: Literal[0]
    cases: dict[str, CaseResult]
    faithfulness: dict[str, VerdictValue]
    metrics: dict[str, Cohort]


def live_identity() -> dict[str, str]:
    identity = measurement_identity()
    return identity | {
        "fixture_scenario": "km029-live-v1",
        "scoring_contract": "km026-v1-km029-v1",
        "review_contract": "km029-local-bound-v1",
        "judge_contract": OllamaJudge().contract_id,
    }


def live_metrics(
    cases: tuple[Case, ...],
    cohorts: dict[str, Cohort],
    exact: dict[str, Fraction],
    verdicts: dict[str, VerdictValue],
) -> None:
    for name in ("recall_at_5", "served_recall_at_3", "tool_accuracy"):
        eligible = sorted(case.id for case in cases if name in _eligibility(case))
        value = cohorts[name]
        cohorts[name] = value.model_copy(
            update={
                "eligible_ids": eligible,
                "eligible": len(eligible),
                "incomplete": len(eligible) - value.measured,
            }
        )
    eligible = sorted(case.id for case in cases if case.id not in NON_JUDGE)
    if not verdicts.keys() <= set(eligible):
        raise ValueError("judge_cohort")
    mean = (
        Fraction(sum(verdict == "PASS" for verdict in verdicts.values()), len(verdicts))
        if verdicts
        else None
    )
    if mean is not None:
        exact["faithfulness"] = mean
    cohorts["faithfulness"] = Cohort(
        eligible_ids=eligible,
        measured_ids=sorted(verdicts),
        eligible=len(eligible),
        measured=len(verdicts),
        incomplete=len(eligible) - len(verdicts),
        mean=float(mean) if mean is not None else None,
    )


def live_reference(
    path: Path, identity: dict[str, str], cases: tuple[Case, ...]
) -> tuple[dict[str, Cohort], dict[str, Fraction]]:
    reference = LiveReference.model_validate(
        reference_data(path, selected_lane=True).get("live")
    )
    if (
        reference.identity != identity
        or reference.cases["N01"].checks["outcome"].status != Status.PASSED
    ):
        raise ValueError("live_identity")
    cohorts, exact = reference_metrics(cases, reference.cases)
    live_metrics(cases, cohorts, exact, reference.faithfulness)
    if (
        any(value.incomplete for value in cohorts.values())
        or cohorts != reference.metrics
    ):
        raise ValueError("live_cohorts")
    return cohorts, exact


def compare_live(
    cases: tuple[Case, ...],
    campaign: Campaign,
    provenance: dict[str, str],
    compare: Path | None,
    write: Path | None,
    review_status: str,
    *,
    identity: dict[str, str] | None = None,
    offline_identity: dict[str, str] | None = None,
    baseline_path: Path = BASELINE,
) -> tuple[int, dict[str, object]]:
    reports = tuple(
        capture.report for capture in campaign.captures if capture.report is not None
    )
    rows = _project(cases, reports)
    violations, incomplete = _hard_findings(cases, rows)
    violations = [x.replace("KM028", "KM029", 1) for x in violations]
    incomplete = [x.replace("KM028", "KM029", 1) for x in incomplete]
    n01 = rows.get("N01")
    if n01 and n01.checks["outcome"].status == Status.FAIL:
        violations.append("KM029 invariant_fail N01 outcome")
    if not campaign.accepts_measurement or review_status in (
        "timeout",
        "invalid",
        "cleanup_failed",
    ):
        incomplete.append("KM029 incomplete_execution")
    identity = identity if identity is not None else live_identity()
    cohorts, exact = _cohorts(cases, rows, reports)
    verdicts = {
        capture.case.id: capture.judge.verdict.verdict
        for capture in campaign.captures
        if capture.judge is not None and capture.judge.verdict is not None
    }
    live_metrics(cases, cohorts, exact, verdicts)
    previous: dict[str, Cohort] = {}
    means: dict[str, Fraction] = {}
    if compare is not None:
        try:
            previous, means = live_reference(compare, identity, cases)
        except OSError, ValueError, KeyError:
            incomplete.append("KM029 live_reference_unavailable_or_incompatible")
    compare_cohorts(
        cohorts, exact, previous, means, violations, incomplete, prefix="KM029"
    )
    if write is not None and not violations and not incomplete:
        try:
            baseline = read_baseline(baseline_path, offline_only=True)
            _reference(baseline_path, offline_identity or measurement_identity(), cases)
            reference_metrics(cases, rows)
            baseline.live = LiveReference(
                identity=identity,
                provenance=provenance,
                external_cost_usd=0,
                cases=rows,
                faithfulness=verdicts,
                metrics=cohorts,
            ).model_dump(mode="json")
            write_json(write, baseline.model_dump(mode="json"))
        except OSError, ValueError:
            incomplete.append("KM029 reference_write_failed")
    code = 1 if violations else 2 if incomplete else 0
    captured = {capture.case.id: capture for capture in campaign.captures}
    findings = violations + incomplete
    for case in cases:
        if verdicts.get(case.id) == "FAIL":
            findings.append(f"KM029 quality_fail {case.id} faithfulness")
    for case in cases:
        row = rows.get(case.id)
        if row is None:
            continue
        for name, group in sorted(_required_checks(case).items()):
            check = row.checks.get(name)
            if (
                check is not None
                and check.group == group
                and check.status == Status.FAIL
                and not _gate_check(case.id, name, group)
                and (case.id, name) != ("N01", "outcome")
            ):
                findings.append(f"KM029 quality_fail {case.id} {name}")
        for metric in ("recall_at_5", "served_recall_at_3", "tool_accuracy"):
            score = row.scores.get(metric)
            if score is not None and score < 1 and metric in _eligibility(case):
                findings.append(f"KM029 quality_fail {case.id} {metric}")
    if campaign.setup_diagnostic is not None and len(findings) < 60:
        findings.append(campaign.setup_diagnostic)
    return code, {
        "format_version": 1,
        "exit_code": code,
        "identity": identity,
        "provenance": provenance,
        "external_cost_usd": 0,
        "cleanup_confirmed": campaign.cleanup,
        "cancelled": campaign.cancelled,
        "campaign_seconds": campaign.elapsed,
        "reason": campaign.reason,
        "requests": campaign.budget.counts,
        "review_status": review_status,
        "metrics": {
            name: cohort.model_dump(mode="json") for name, cohort in cohorts.items()
        },
        "findings": findings[:60],
        "cases": {
            case.id: public_case(
                case.id,
                captured.get(case.id),
                rows.get(case.id),
                verdicts.get(case.id),
                campaign.reason,
            )
            for case in cases
        },
    }


def totals(usage: Iterable[TokenUsage | None], expected: int) -> dict[str, int | None]:
    known = tuple(entry for entry in usage if entry is not None)
    return {
        "measured": len(known),
        "attempted": expected,
        "prompt": sum(entry.prompt for entry in known)
        if known or not expected
        else None,
        "completion": sum(entry.completion for entry in known)
        if known or not expected
        else None,
        "total": sum(entry.total for entry in known) if known or not expected else None,
    }


def public_case(
    case_id: str,
    capture: CaseCapture | None,
    result: CaseResult | None,
    verdict: VerdictValue | None,
    stop: str | None = None,
) -> dict[str, object]:
    if capture is None:
        return {
            "execution": "unrun",
            "reason": stop or "not_started",
            "judge_status": "inapplicable" if case_id in NON_JUDGE else "unrun",
        }
    record = capture.record
    sends = sum(send.kind in ("generation", "agent") for send in record.sends)
    usage = (
        [step.usage for step in record.agent.state.history]
        if record.agent
        else [entry.usage for entry in record.validations]
    )
    judge = capture.judge
    projected = result.model_dump(mode="json") if result else None
    if projected is not None and capture.report is not None:
        for key, finding in projected["checks"].items():
            check = capture.report.checks[key]
            finding["reason"] = (
                "capture_failed"
                if check.reason == "capture_failed"
                else f"{key}_{check.status.value}"
            )
    return {
        "execution": capture.execution,
        "seconds": capture.latency,
        "requests": capture.requests,
        "result": projected,
        "usage": totals(usage, sends),
        "judge_status": capture.judge_status,
        "faithfulness": verdict,
        "judge_usage": totals(
            [judge.usage] if judge else [], capture.requests.get("judge", 0)
        ),
        "judge_seconds": judge.elapsed_seconds if judge else None,
        "forbidden_server_attempts": capture.server_forbidden,
        "server_arrivals": capture.server_arrivals,
        "server_rejected": capture.server_rejected,
        "server_unobservable": capture.server_unobservable,
    }


async def capture_workspace_closed(
    control: Path, capture: Path, deadline: float
) -> bool:
    # The launcher owns the capture tree. It acknowledges deletion only after
    # the child has released capture resources and signalled readiness.
    if asyncio.get_running_loop().time() >= deadline:
        return False
    write_json(control / "capture.ready", {"ready": True})
    try:
        async with asyncio.timeout_at(deadline):
            while not (control / "capture.cleaned").is_file():
                if (control / "stop").exists():
                    return False
                await asyncio.sleep(0.05)
    except TimeoutError:
        return False
    return asyncio.get_running_loop().time() < deadline and not capture.exists()


def failure_report(path: Path, reason: str) -> int:
    try:
        write_json(
            path,
            {
                "format_version": 1,
                "exit_code": 2,
                "reason": reason,
                "cleanup_confirmed": False,
            },
        )
    except OSError:
        print("KM029 report_write_failed")
    return 2


def runtime_file_hash(path: Path) -> str:
    for location in (*path.parents, path):
        info = location.lstat()
        if (
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0)
            & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise LiveFailure("runtime_path")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def qualified_loaded_context(data: object) -> int:
    if not isinstance(data, dict) or not isinstance(rows := data.get("models"), list):
        raise LiveFailure("context_unattributable")
    matches = [
        row for row in rows if isinstance(row, dict) and row.get("name") == JUDGE_MODEL
    ]
    if (
        len(matches) != 1
        or matches[0].get("digest") not in (JUDGE_DIGEST, f"sha256:{JUDGE_DIGEST}")
        or type(matches[0].get("context_length")) is not int
        or matches[0]["context_length"] != 4096
    ):
        raise LiveFailure("context_unattributable")
    return 4096


def check_judge_template(models: Path) -> None:
    manifest = (
        models / "manifests" / "registry.ollama.ai" / "library" / "ministral-3" / "8b"
    )
    if runtime_file_hash(manifest) != JUDGE_DIGEST:
        raise LiveFailure("judge_manifest_identity")
    data = decode_strict_json(manifest.read_bytes())
    if not isinstance(data, dict) or not isinstance(layers := data.get("layers"), list):
        raise LiveFailure("judge_template_identity")
    templates = [
        layer.get("digest")
        for layer in layers
        if isinstance(layer, dict)
        and layer.get("mediaType") == "application/vnd.ollama.image.template"
    ]
    if (
        templates != [f"sha256:{JUDGE_TEMPLATE}"]
        or runtime_file_hash(models / "blobs" / f"sha256-{JUDGE_TEMPLATE}")
        != JUDGE_TEMPLATE
    ):
        raise LiveFailure("judge_template_identity")


async def qualify_context(executable: Path, models: Path, output: Path) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 120
    teardown: float | None = None
    work_cancelled = False

    def cleanup_deadline() -> float:
        nonlocal teardown
        if teardown is None:
            teardown = teardown_limit(deadline)
        return teardown

    stack = AsyncExitStack()
    try:
        async with asyncio.timeout_at(deadline):
            check_judge_template(models)
            campaign = Campaign(
                deadline,
                budget=Budget(
                    counts={},
                    phase_limits={"inventory": 1, "judge": 1, "context": 1},
                    request_limit=3,
                ),
            )
            pid = await ollama(stack, executable, models)
            await inventory(
                ProviderTransport(campaign, "inventory"), {JUDGE_MODEL: JUDGE_DIGEST}
            )
            judge = OllamaJudge(lambda: ProviderTransport(campaign, "judge"))
            if not judge_context_fits(request_body(QUALIFICATION_SUBJECT)):
                raise LiveFailure("judge_context")
            result = await judge.judge(QUALIFICATION_SUBJECT)
            if (
                result.verdict is None
                or result.verdict.verdict != "PASS"
                or result.attempts != 1
                or result.cleanup_confirmed is not True
            ):
                raise LiveFailure("qualification_judgment")
            if await listeners(11434) != {pid}:
                raise LiveFailure("context_unattributable")
            async with (
                httpx2.AsyncClient(
                    trust_env=False,
                    transport=ProviderTransport(campaign, "context"),
                    follow_redirects=False,
                    timeout=10,
                ) as client,
                client.stream("GET", ORIGIN + "/api/ps") as response,
            ):
                if response.status_code != 200:
                    raise LiveFailure("context_unattributable")
                context = qualified_loaded_context(
                    decode_strict_json(await read_bounded_body(response, 524_288))
                )
            if await listeners(11434) != {pid}:
                raise LiveFailure("context_unattributable")
            require_timely(deadline, "qualification_work_deadline")
    except asyncio.CancelledError:
        work_cancelled = True
        raise
    finally:
        closed, cancelled = await close_owned_stack(
            stack, cleanup_deadline(), lambda: None
        )
        if cancelled:
            raise asyncio.CancelledError
        if not closed and not work_cancelled:
            raise LiveCleanupFailure("qualification_cleanup")
    require_timely(cleanup_deadline(), "qualification_teardown_deadline")
    write_json(
        output,
        {
            "source": "ollama_api_ps",
            "ollama_version": "0.40.26",
            "effective_context": context,
            "model_digest": JUDGE_DIGEST,
            "template_digest": JUDGE_TEMPLATE,
            "ollama_sha256": OLLAMA_EXE,
            "models_path": str(models),
            "cold_start": OLLAMA_COLD_START,
            "judge_request_sha256": sha256(
                request_body(QUALIFICATION_SUBJECT)
            ).hexdigest(),
        },
    )


def runtime_preflight(args: argparse.Namespace) -> None:
    config = args.docker_config
    name = sha256(b"desktop-linux").hexdigest()
    metadata = config / "contexts" / "meta" / name / "meta.json"
    # This is a dedicated synthetic Docker CLI configuration reviewed by the
    # owner. Never inspect a developer's general Docker config or credentials.
    for folder, allowed in (
        (config, {"contexts"}),
        (config / "contexts", {"meta"}),
        (metadata.parent.parent, {name}),
        (metadata.parent, {"meta.json"}),
    ):
        info = folder.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or getattr(info, "st_file_attributes", 0)
            & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or {entry.name for entry in folder.iterdir()} != allowed
        ):
            raise LiveFailure("docker_preflight")
    if runtime_file_hash(args.ollama_exe) != OLLAMA_EXE:
        raise LiveFailure("ollama_executable_identity")
    check_judge_template(args.models)
    info = metadata.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise LiveFailure("docker_preflight")
    data = decode_strict_json(metadata.read_bytes())
    if (
        not isinstance(data, dict)
        or data.get("Name") != "desktop-linux"
        or data.get("Endpoints")
        != {"docker": {"Host": DOCKER_ENDPOINT, "SkipTLSVerify": False}}
    ):
        raise LiveFailure("docker_preflight")
    os.environ["DOCKER_CONFIG"] = str(config)


async def run_live(args: argparse.Namespace) -> int:
    try:
        corpus, cases = load_dataset()
        identity = live_identity()
        offline_identity = measurement_identity()
    except OSError, ValueError, RecursionError:
        return failure_report(args.report, "initialization_failed")
    loop = asyncio.get_running_loop()
    run_id = uuid4().hex
    args.launcher_started = loop.time() - max(0, time.time() - args.launcher_epoch)
    args.setup_deadline = args.launcher_started + SETUP
    try:
        if loop.time() >= args.setup_deadline:
            return failure_report(args.report, "setup_deadline")
        runtime_preflight(args)
        if loop.time() >= args.setup_deadline:
            return failure_report(args.report, "setup_deadline")
    except OSError, ValueError, LiveFailure:
        return failure_report(args.report, "runtime_preflight_failed")
    campaign = Campaign(args.launcher_started + WORK)
    provenance = {
        "base_revision": args.revision,
        "source_sha256": args.source_sha256,
        "invocation_sha256": args.invocation_sha256,
        "ollama_sha256": OLLAMA_EXE,
        "ollama_version": "0.40.26",
        "ollama_configured_context": OLLAMA_COLD_START["OLLAMA_CONTEXT_LENGTH"],
        "ollama_effective_context": "unmeasured",
        "python": ".".join(map(str, sys.version_info[:3])),
        "postgres_image": IMAGE,
        "rag_model": MODELS[RAG_MODEL],
        "agent_model": MODELS[AGENT_MODEL],
        "rag_system_sha256": content_hash(RAG_INSTRUCTIONS),
        "agent_system_sha256": content_hash(AGENT_INSTRUCTIONS),
        "rag_max_request_bytes": "3584",
        "agent_reasoning_effort": "none",
        "ollama_parallelism": "1",
        "retrieval_policy": "hybrid-rrf-pre-slice-5-serve-3",
        "embedding_model": ACTIVE_PROFILE.digest,
        "judge_model": JUDGE_DIGEST,
    }
    review_status = "skipped"
    review_task: asyncio.Task[tuple[tuple[SemanticAssessment, ...], str]] | None = None

    owner = asyncio.current_task()
    if owner is None:
        return failure_report(args.report, "initialization_failed")

    def request_stop() -> None:
        working = campaign.teardown_deadline is None
        if not campaign.cancel(args.control):
            return
        if working:
            owner.cancel()
        if review_task is not None:
            review_task.cancel()

    def observe_launcher_stop() -> None:
        if (args.control / "stop").exists():
            request_stop()

    async def watch_stop() -> None:
        while not (args.control / "stop").exists():
            await asyncio.sleep(0.05)
        request_stop()

    # Ctrl+C enters the same teardown reserve as the launcher's stop marker.
    previous = signal.signal(
        signal.SIGINT, lambda *_: loop.call_soon_threadsafe(request_stop)
    )
    stop_watch = asyncio.create_task(watch_stop(), name="km029-launcher-stop")
    try:
        if (args.control / "stop").exists():
            return failure_report(args.report, "launcher_stopped")
        write_json(args.control / "campaign.started", {"started": True})
        try:
            await run_campaign(campaign, args, run_id, corpus, cases)
        except asyncio.CancelledError:
            campaign.cancel(args.control)
        if campaign.resources_closed and campaign.teardown_deadline is not None:
            try:
                campaign.cleanup = await capture_workspace_closed(
                    args.control,
                    BASELINE.parent.parent,
                    campaign.teardown_deadline,
                )
                require_timely(campaign.teardown_deadline, "capture_workspace_cleanup")
            except OSError, LiveFailure:
                campaign.cleanup = False
            if not campaign.cleanup:
                campaign.stop("capture_workspace_cleanup")
        campaign.elapsed = loop.time() - args.launcher_started
        await asyncio.sleep(0)
        observe_launcher_stop()
        if campaign.accepts_measurement and campaign.fixtures:

            async def review_if_admitted() -> tuple[
                tuple[SemanticAssessment, ...], str
            ]:
                observe_launcher_stop()
                if not campaign.accepts_measurement:
                    return (), "skipped"
                return await review(
                    args.review_directory,
                    run_id,
                    300 if args.actions else 1200,
                    campaign.captures,
                )

            review_task = asyncio.create_task(review_if_admitted(), name="km029-review")
            try:
                decisions, review_status = await review_task
            except OSError:
                review_status = "cleanup_failed"
            else:
                for capture in campaign.captures:
                    capture.report = assess_capture(
                        capture, campaign.fixtures, decisions
                    )
    except asyncio.CancelledError:
        campaign.cancel(args.control)
    finally:
        stop_watch.cancel()
        await asyncio.gather(stop_watch, return_exceptions=True)
        observe_launcher_stop()
        signal.signal(signal.SIGINT, previous)
    if campaign.cleanup and args.review_directory.exists():
        try:
            args.review_directory.rmdir()
        except OSError:
            review_status = "cleanup_failed"
    code, report = compare_live(
        cases,
        campaign,
        provenance,
        args.compare,
        args.write_baseline,
        review_status,
        identity=identity,
        offline_identity=offline_identity,
        baseline_path=args.control / "baseline.json",
    )
    try:
        write_json(args.report, report | {"run_id": run_id})
    except OSError:
        print("KM029 report_write_failed")
        return 1 if code == 1 else 2
    print(f"KM029 exit {code}")
    return code


def live_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compare", type=Path)
    mode.add_argument("--write-baseline", type=Path)
    mode.add_argument("--report-only", action="store_true")
    for path in (
        "report",
        "review-directory",
        "ollama-exe",
        "docker-exe",
        "models",
        "control",
        "docker-config",
    ):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--invocation-sha256", required=True)
    parser.add_argument("--launcher-epoch", required=True, type=float)
    parser.add_argument("--max-cases", required=True, type=int, choices=(18,))
    parser.add_argument("--max-cost-usd", required=True, type=int, choices=(0,))
    parser.add_argument("--actions", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = BASELINE.parent.parent
        if (
            os.name != "nt"
            or sys.version_info[:3] != (3, 14, 10)
            or (root / ".env").exists()
            or not re.fullmatch("[a-f0-9]{40}", args.revision)
            or not re.fullmatch("[a-f0-9]{64}", args.source_sha256)
            or not re.fullmatch("[a-f0-9]{64}", args.invocation_sha256)
            or args.report.exists()
            or args.report.parent != args.control
            or args.report.name != "report.json"
            or args.control != root.parent
            or args.control.name != "km029-source"
            or not args.review_directory.is_dir()
            or args.review_directory.is_symlink()
            or any(args.review_directory.iterdir())
            or args.review_directory.resolve().is_relative_to(root)
            or args.report.resolve().is_relative_to(args.review_directory.resolve())
            or (
                args.write_baseline is not None
                and (
                    args.write_baseline.exists()
                    or args.write_baseline.resolve() == args.report.resolve()
                )
            )
            or (args.actions and args.write_baseline is not None)
        ):
            raise LiveFailure("launcher_preflight")
        return asyncio.run(run_live(args))
    except Exception, KeyboardInterrupt:  # noqa: BLE001 - Sanitize the live CLI boundary.
        print("KM029 launcher_failed")
        if (
            args.report.parent == args.control
            and args.report.name == "report.json"
            and args.control == BASELINE.parent.parent.parent
            and args.control.name == "km029-source"
        ):
            return failure_report(args.report, "launcher_failed")
        return 2


def qualification_main() -> int:
    parser = argparse.ArgumentParser(
        description="Qualify the pinned local Judge context.", allow_abbrev=False
    )
    parser.add_argument("--qualify-context", required=True, action="store_true")
    parser.add_argument("--ollama-exe", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--context-evidence", required=True, type=Path)
    parser.add_argument("--expected-module-sha256", required=True)
    args = parser.parse_args()
    try:
        executable = args.ollama_exe.resolve(strict=True)
        models = args.models.resolve(strict=True)
        output = args.context_evidence
        if (
            os.name != "nt"
            or sys.version_info[:3] != (3, 14, 10)
            or not args.ollama_exe.is_absolute()
            or not args.models.is_absolute()
            or not output.is_absolute()
            or output.exists()
            or output.resolve().is_relative_to(BASELINE.parent.parent)
            or runtime_file_hash(Path(__file__).resolve())
            != args.expected_module_sha256
        ):
            raise LiveFailure("qualification_preflight")
        asyncio.run(qualify_context(executable, models, output))
    except (
        OSError,
        ValueError,
        TimeoutError,
        httpx2.HTTPError,
        GroundedAnswerError,
        LiveFailure,
        KeyboardInterrupt,
    ):
        print("KM029 qualification_incomplete")
        return 2
    print("KM029 qualification_complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(qualification_main())
