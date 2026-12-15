# Knowledge Minder Architecture

## C1 — System Context

Solid arrows show current interactions. Dashed arrows show planned integrations.

```mermaid
flowchart LR
    User["Person · Knowledge base user"]
    KM["Software system · Knowledge Minder"]
    LLM["External software system · Ollama (internal workflow)"]
    User -->|"Creates and retrieves documents via HTTP"| KM
    User -->|"Posts questions and receives SSE answers"| KM
    KM -->|"Plans source use and requests a grounded answer"| LLM
```

## C2 — Container Diagram

```mermaid
flowchart LR
    User["Person · Knowledge base user"]
    LLM["External system · Ollama (internal workflow)"]
    subgraph KM["Knowledge Minder"]
        Web["Web frontend · React (planned)"]
        API["Backend · FastAPI / Uvicorn (implemented)"]
        PG[("Database · PostgreSQL (implemented)")]
    end
    User -->|"HTTP / JSON and SSE"| API
    API -->|"Parameterized SQL via asyncpg"| PG
    User -.->|"Uses web UI"| Web
    Web -.->|"Calls backend API"| API
    API -->|"Internal async provider requests"| LLM
```

The migration CLI uses the backend's database settings and runs separately from the HTTP process. The liveness route requires no database connection.

## Backend boundaries

FastAPI routers handle HTTP, Pydantic schemas handle request and response models, and the document service coordinates PostgreSQL operations. The isolated `app.domain` package holds document text rules and the async `GroundedAnswerGenerator` port with immutable context and candidate types. Request validators call the text rules. A deterministic test fake implements the port structurally. The Ollama adapter owns HTTP, wire schemas and response validation. The composition boundary owns a request-scoped client and execution controller. The internal [answer service](../../backend/app/services/grounded_answers.py) shares both across the optional `GroundedSourcePlanner` and final generator. The [answer router](../../backend/app/routers/answers.py) validates the POST body and sends headers before invoking that service.

The endpoint owns a request-scoped TaskGroup with one sender and one disconnect listener. The sender awaits each ASGI send directly. Service progress callbacks run within the shared deadline, including the time spent waiting for downstream capacity. The authorized excerpt reader signals tool start. The service reports completion after evidence fitting or a vanished row. Ollama requests remain non-streaming. Only the validated result reaches the final frame.

Each send has a five-second limit. The sender reserves its sole terminal attempt before sending. A deadline between sends can produce an error frame. An interrupted send closes delivery permanently. Disconnect stops the workflow, and response completion stops the listener. Both tasks finish before return.

The service relies on caller authorization and restricts proposals to the supplied IDs that resolve to metadata. Each bounded PostgreSQL read releases its connection before provider I/O. The service freezes primary evidence before planning and pairs one proposal with its result. Only disclosed excerpts can support citations. A validation retry reuses that exchange without another read. Both adapters size requests with the same builders used for sending.

Import Linter checks the domain boundary and the independence of persistence from HTTP, provider adapters and service orchestration. The checks cover static import chains within the application and the named external packages at the edges of that graph. The external denylist is finite. Runtime security and a universal standard-library-only restriction are outside the guarantees of these contracts.

See [ADR 0001](../adr/0001-architecture-and-ai-boundary.md) for the architecture decision and the [KM-007 specification](../../context/specs/02-architecture-and-ai-boundary.md) for acceptance criteria.
