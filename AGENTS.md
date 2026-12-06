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

- Use `backend/app/main.py` as the FastAPI application entry point. Keep HTTP handling in routers, request and response models in Pydantic schemas, and application logic in services.
- Keep document text rules and the provider-independent AI port in `backend/app/domain/`, isolated from HTTP, configuration, and persistence. See the [architecture overview](docs/architecture/overview.md).
- Keep PostgreSQL access through `asyncpg` in `backend/app/database/`, separate from HTTP handling. Place schema changes in SQL migrations under `backend/migrations/`.
- Define backend configuration in `backend/app/core/config.py`. When adding `.env.example`, use placeholders for values that developers supply locally.
- Keep the first implementation within the initial milestone described in the product specification. Leave detailed document schemas and HTTP contracts to the implementation tasks that introduce them.

## Hard rules

- Never commit secrets, API keys, or real `.env` files.
- Do not execute destructive commands without explicit approval, including `git push --force`, `git reset --hard`, `rm -rf`, `docker compose down -v`, and `DROP DATABASE`.
- Do not push directly to `main` or merge pull requests without review.
- Do not bypass or disable tests, linting, or type checking.
- Do not use Defensive Masking or silent exception handlers.
- Do not make real network or LLM calls in unit tests.

## Backend setup and run

Install uv 0.13.10 and run these commands from the repository root.

```sh
uv python install 3.14.10
uv sync --locked --directory backend
uv run --locked --directory backend python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Check `GET http://127.0.0.1:8000/health` for HTTP 200 and `{"status":"ok"}`. Stop the server with `Ctrl+C`.

## Verification

- For backend changes, run these checks from the repository root.

  ```sh
  uv run --locked --directory backend python -m pytest tests -m "not postgres" --hypothesis-show-statistics
  uv run --locked --directory backend python -m ruff check app tests
  uv run --locked --directory backend python -m ruff format --check app tests
  uv run --locked --directory backend python -m mypy app tests
  uv run --locked --directory backend lint-imports --no-cache
  ```

- For PostgreSQL integration tests, follow the [isolated test procedure](README.md#postgresql-integration-tests).
- For changes affecting the local PostgreSQL service, follow the connectivity and restart verification in [README.md](README.md#connectivity-and-restart-verification).
- For frontend changes, use Vitest with React Testing Library for tests, ESLint for linting, and the TypeScript compiler for type checking once configured. Run the Vite build when relevant.
- For documentation changes, check relative links and verify that statements about available features and commands match the repository. Report the results of actual checks and identify any relevant checks that could not run.
