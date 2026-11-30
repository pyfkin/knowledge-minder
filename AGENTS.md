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
- Keep PostgreSQL access through `asyncpg` in `backend/app/database/`, separate from HTTP handling. Place schema changes in SQL migrations under `backend/migrations/`.
- Define backend configuration in `backend/app/core/config.py`. When adding `.env.example`, use placeholders for values that developers supply locally.
- Keep the first implementation within the initial milestone described in the product specification. Leave detailed document schemas and HTTP contracts to the implementation tasks that introduce them.

## Verification
- For backend changes, run the following verification commands from `backend/` using PowerShell:

  ```powershell
  & .\.venv\Scripts\python.exe -m pytest tests
  & .\.venv\Scripts\python.exe -m ruff check app tests
  & .\.venv\Scripts\python.exe -m ruff format --check app tests
  & .\.venv\Scripts\python.exe -m mypy app tests
  ```

- For changes affecting PostgreSQL, run the integration tests as documented in [README.md](README.md).
- For frontend changes, use Vitest with React Testing Library for tests, ESLint for linting, and the TypeScript compiler for type checking once configured. Run the Vite build when relevant.
- For documentation changes, check relative links and verify that statements about available features and commands match the repository. Report the results of actual checks and identify any relevant checks that could not run.
