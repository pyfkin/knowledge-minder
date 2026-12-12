# Knowledge Minder Architecture

## C1 — System Context

Solid arrows show current interactions. Dashed arrows show planned integrations.

```mermaid
flowchart LR
    User["Person · Knowledge base user"]
    KM["Software system · Knowledge Minder"]
    LLM["External software system · LLM provider (planned)"]
    User -->|"Creates and retrieves documents via HTTP"| KM
    User -.->|"Asks questions and reviews cited answers (planned)"| KM
    KM -.->|"Requests a candidate answer from selected excerpts (planned)"| LLM
```

## C2 — Container Diagram

```mermaid
flowchart LR
    User["Person · Knowledge base user"]
    LLM["External system · LLM provider (planned)"]
    subgraph KM["Knowledge Minder"]
        Web["Web frontend · React (planned)"]
        API["Backend · FastAPI / Uvicorn (implemented)"]
        PG[("Database · PostgreSQL (implemented)")]
    end
    User -->|"HTTP / JSON"| API
    API -->|"Parameterized SQL via asyncpg"| PG
    User -.->|"Uses web UI"| Web
    Web -.->|"Calls backend API"| API
    API -.->|"Async provider request"| LLM
```

The migration CLI uses the backend's database settings and runs separately from the HTTP process. The liveness route requires no database connection.

## Backend boundaries

FastAPI routers handle HTTP, Pydantic schemas handle request and response models, and the document service coordinates PostgreSQL operations. The isolated `app.domain` package holds document text rules and the async `GroundedAnswerGenerator` port with immutable context and candidate types. Request validators call the text rules. A deterministic test fake implements the port structurally. The Ollama adapter owns HTTP, wire schemas and response validation. The composition boundary owns a request-scoped client and execution controller. Offline tests exercise that composition. Application orchestration and the answer API are planned.

Import Linter checks the domain boundary and the independence of persistence from HTTP, provider adapters and service orchestration. The checks cover static import chains within the application and the named external packages at the edges of that graph. The external denylist is finite. Runtime security and a universal standard-library-only restriction are outside the guarantees of these contracts.

See [ADR 0001](../adr/0001-architecture-and-ai-boundary.md) for the architecture decision and the [KM-007 specification](../../context/specs/02-architecture-and-ai-boundary.md) for acceptance criteria.
