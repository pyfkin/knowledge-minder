# Knowledge Minder

Knowledge Minder is an educational Smart Knowledge Base Assistant developed as a capstone project for the Coders / Edge of Tomorrow AI-assisted software development course. The product will help users manage knowledge base documents, get answers grounded in those documents with source citations, and identify potentially outdated or contradictory documentation.

**Course track** — Track 1 — AI-First Web Service / SaaS Backend.

Knowledge base documents can become outdated or contradict one another. When answers lack clear references, users struggle to verify them against the source documents.

## Project status

The repository provides a FastAPI backend with a liveness endpoint, automated application checks, and Docker Compose configuration for local PostgreSQL. Document creation and retrieval, application persistence in PostgreSQL, and SQL migrations are planned.

## Five-week course roadmap

The roadmap describes planned course milestones. W1–W2 cover the engineering foundation and document management. W3–W5 add AI capabilities and prepare the service for production.

| Week | Planned scope |
| --- | --- |
| W1 | Project foundation, agent configuration, FastAPI, PostgreSQL, SQL migrations, and a basic document API |
| W2 | Document management, Test-First development, property-based and integration testing, API contracts, and architecture and security review |
| W3 | LLM integration, structured outputs, streaming, hybrid RAG, and source citations |
| W4 | Agent workflows, MCP integration, document analysis, and AI evaluations |
| W5 | Production readiness, observability, cost and latency management, fallbacks, guardrails, and portfolio preparation |

## Selected technology stack

| Area | Tools |
| --- | --- |
| Frontend | React, TypeScript, Ant Design, Vite |
| Backend | CPython 3.14.10, uv, FastAPI, Pydantic, Pydantic Settings, Uvicorn |
| Database | PostgreSQL 17.12, Docker Compose, asyncpg, SQL migrations |
| Backend verification | pytest, FastAPI TestClient with httpx2, Ruff, mypy |
| Frontend verification | Vitest, React Testing Library, ESLint, TypeScript compiler |

See the [product specification](context/product-spec.md) for functional requirements, milestone scope, and open technical decisions.

## Backend setup

Install uv 0.13.10 and run the following commands from the repository root.

```sh
uv python install 3.14.10
uv sync --locked --directory backend
```

On Windows, select `backend/.venv/Scripts/python.exe` as the PyCharm project interpreter. Repeat the locked sync after pulling dependency changes. Plain `python` on the system `PATH` may select a different interpreter.

```sh
uv run --locked --directory backend python --version
uv run --locked --directory backend python -m pytest --version
uv run --locked --directory backend python -m ruff --version
uv run --locked --directory backend python -m mypy --version
uv run --locked --directory backend python -m uvicorn --version
```

## Run and verify the backend

From the repository root, start the application.

```sh
uv run --locked --directory backend python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

`GET http://127.0.0.1:8000/health` returns HTTP 200 with `{"status": "ok"}`. Open Swagger UI at `http://127.0.0.1:8000/docs` or retrieve the OpenAPI document at `http://127.0.0.1:8000/openapi.json`. Swagger UI loads its browser assets from a CDN. Stop the server with `Ctrl+C`.

Run the automated checks from the repository root. The application and its tests run without PostgreSQL or a local `.env` file.

```sh
uv run --locked --directory backend python -m pytest tests
uv run --locked --directory backend python -m ruff check app tests
uv run --locked --directory backend python -m ruff format --check app tests
uv run --locked --directory backend python -m mypy app tests
```

## Local PostgreSQL

On Windows, run Docker Desktop with the `desktop-linux` context. The setup uses Docker Engine 29.9.3 and Docker Compose 5.7.1.

From the repository root, copy [`.env.example`](.env.example) to `.env` on first setup and replace `POSTGRES_PASSWORD` with a local password. The optional `POSTGRES_PORT` defaults to `5432`. Set it to a free port if the default is in use.

```powershell
if (-not (Test-Path -LiteralPath .env)) { Copy-Item .env.example .env }
```

After configuring `.env`, validate and start the service.

```powershell
docker --context desktop-linux compose --env-file .env config --quiet
docker --context desktop-linux compose --env-file .env up --detach --wait --wait-timeout 60 db
docker --context desktop-linux compose --env-file .env ps db
```

The [Compose service](compose.yaml) publishes PostgreSQL on `127.0.0.1` and stores data in the `postgres-data` named volume. To stop the service and retain its data, run `docker --context desktop-linux compose --env-file .env stop db`. Use the `up` command above to start it again. The image uses `POSTGRES_DB`, `POSTGRES_USER` and `POSTGRES_PASSWORD` when initializing an empty volume. Existing database roles and passwords are managed inside PostgreSQL.

### Connectivity and restart verification

Run this from the repository root while the development database is running. It runs `SELECT 1`, writes a row to a uniquely named disposable table, restarts `db`, and checks that the row survives. The script drops that table and verifies its removal.

```powershell
@'
import asyncio
from contextlib import asynccontextmanager
import os
import subprocess
from uuid import uuid4

import asyncpg


@asynccontextmanager
async def database():
    connection = await asyncpg.connect(
        host="127.0.0.1",
        port=int(os.environ.get("POSTGRES_PORT") or "5432"),
        database=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        timeout=10,
    )
    try:
        yield connection
    finally:
        await connection.close()


async def verify():
    table = f"km002_probe_{uuid4().hex}"
    compose = ["docker", "--context", "desktop-linux", "compose", "--env-file", ".env"]
    async with database() as connection:
        assert await connection.fetchval("SELECT 1") == 1
        print("SELECT 1 passed", flush=True)
        async with connection.transaction():
            await connection.execute(f"CREATE TABLE {table} (value integer NOT NULL)")
            await connection.execute(f"INSERT INTO {table} VALUES ($1)", 1)
        print(f"Created verification table {table}", flush=True)

    try:
        subprocess.run([*compose, "restart", "db"], check=True)
        subprocess.run([*compose, "up", "--detach", "--wait", "--wait-timeout", "60", "db"], check=True)
        async with database() as connection:
            assert await connection.fetchval(f"SELECT value FROM {table}") == 1
        print("The row survived the restart", flush=True)
    finally:
        async with database() as connection:
            await connection.execute(f"DROP TABLE {table}")
            assert await connection.fetchval("SELECT to_regclass($1)", table) is None
        print("Verification table removed", flush=True)


asyncio.run(verify())
'@ | uv --no-python-downloads run --project backend --locked --env-file .env python -
```
