# Knowledge Minder project instructions

## Project context

`context/` contains product specifications and project-level engineering context. Consult relevant documents there before planning or implementing changes. Start with the [product specification](context/product-spec.md) for product scope, milestone boundaries, and open decisions.

## Intended repository structure

Add directories and files incrementally as implementation tasks need them. This tree describes the intended layout.

```text
.
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── core/
│   │   │   └── config.py
│   │   ├── domain/
│   │   ├── routers/
│   │   ├── services/
│   │   ├── schemas/
│   │   └── database/
│   ├── migrations/
│   ├── tests/
│   └── pyproject.toml
├── frontend/
├── context/
│   └── product-spec.md
├── .env.example
├── .gitignore
├── AGENTS.md
└── README.md
```

## Architecture conventions

- Follow [ADR 0001](docs/adr/0001-architecture-and-ai-boundary.md) and the [threat model](docs/security/threat-model.md). Keep all configured Import Linter contracts active and preserve persistence independence from HTTP and service orchestration.
- Use `backend/app/main.py` as the FastAPI application entry point. Keep HTTP handling in routers, request and response models in Pydantic schemas, and application logic in services.
- Keep document text rules and the provider-independent AI port in `backend/app/domain/`, isolated from HTTP, configuration, and persistence. See the [architecture overview](docs/architecture/overview.md).
- Keep PostgreSQL access through `asyncpg` in `backend/app/database/`, separate from HTTP handling. Place schema changes in SQL migrations under `backend/migrations/`.
- Define backend configuration in `backend/app/core/config.py`. When adding `.env.example`, use placeholders for values that developers supply locally.
- Keep implementation within the approved milestone and task scope defined by the product specification and applicable task specifications. Leave detailed document schemas and HTTP contracts to the implementation tasks that introduce them.

## Hard rules

- Prevent direct and indirect access to real secrets during engineering checks. Do not read or commit real secret files or hardcode real credentials. Use only the permissions and data the task requires. Repository instructions guide conduct and `.gitignore` controls Git path handling. Enforced file access restrictions require separate OS or sandbox controls.
- Do not use `shell=True`, `eval`, unsafe deserialization, or unjustified security-error suppression. Obtain explicit approval for each narrowly scoped security exception and document its rule, location, rationale, and residual risk.
- Publish safe diagnostics. Keep credentials, DSNs, payloads, and unrestricted subprocess output out of reports and shared logs.
- Do not execute destructive commands without explicit approval, including `git push --force`, `git reset --hard`, `rm -rf`, `docker compose down -v`, and `DROP DATABASE`.
- Do not push directly to `main` or merge pull requests without review.
- Do not bypass or disable tests, linting, or type checking.
- Do not use Defensive Masking or silent exception handlers.
- Do not make real network or LLM calls in unit tests.
- The project owner performs staging, commits, pushes, pull request creation, and merges.
- The agent may inspect Git state and prepare commit messages and pull request descriptions.

## Dependency Approval Gate

Before changing dependencies, installing packages, resolving dependencies, synchronizing environments, or upgrading tools, present the purpose, exact versions and sources, and the relevant runtime, transitive dependency, and lockfile impact. Obtain explicit approval before proceeding.

## Backend setup and run

Install uv 0.13.10 and run these commands from the repository root.

```sh
uv python install 3.14.10
uv sync --locked --directory backend
uv run --locked --directory backend python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Check `GET http://127.0.0.1:8000/health` for HTTP 200 and `{"status":"ok"}`. Stop the server with `Ctrl+C`.

## Verification

Run the mandatory local backend verification from the repository root with the existing backend environment. See the [verification workflow](README.md#local-backend-verification) for prerequisites, platform status, and safe diagnostics.

```powershell
& .\backend\.venv\Scripts\python.exe -I -S -B .\backend\verify.py
```

```sh
./backend/.venv/bin/python -I -S -B backend/verify.py
```

- Run PostgreSQL integration tests separately using the [isolated test procedure](README.md#postgresql-integration-tests). Follow the separate [extended SAST, SCA, and PR secret-pattern review procedures](README.md#extended-verification) when applicable.
- Report checks based on actual evidence. Distinguish current runs, historical results, simulations, failures, skipped checks, and incomplete verification.
- For changes affecting the local PostgreSQL service, follow the connectivity and restart verification in [README.md](README.md#connectivity-and-restart-verification).
- For frontend changes, use Vitest with React Testing Library for tests, ESLint for linting, and the TypeScript compiler for type checking once configured. Run the Vite build when relevant.
- For documentation changes, check relative links and verify that statements about available features and commands match the repository. Report the results of actual checks and identify any relevant checks that could not run.
