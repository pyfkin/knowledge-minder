# KM-007 — Architecture and AI Boundary

## Objective

Preserve the [document API and persistence contracts](01-core-module.md) while isolating existing document rules and defining a provider-independent boundary for the [product's planned answers with citations](../product-spec.md). Verify the boundaries with static import contracts.

## Architecture and AI port

- Keep the layered backend. Put `require_nonblank` and `require_valid_text` in `app.domain.documents`, using the standard library. The existing Pydantic validators delegate to these rules. `app.services.documents` continues to coordinate PostgreSQL operations and use the existing schemas and database settings. It sits outside the isolated domain core.
- In `app.domain.grounded_answers`, define frozen dataclasses `DocumentExcerpt(document_id: UUID, text: str)` and `GroundedAnswerCandidate(text: str, cited_document_ids: tuple[UUID, ...])`. Define `GroundedAnswerGenerator` as a `Protocol` with `async def generate(self, *, question: str, excerpts: tuple[DocumentExcerpt, ...]) -> GroundedAnswerCandidate`.
- The port accepts a question and excerpts selected by the application. Treat the question, excerpts and returned candidate as untrusted data. A future adapter owns provider configuration, credentials and trusted instructions. Application code owns source selection, authorization, citation checks and external action decisions. The port carries data only and grants no tool, SQL, filesystem or network access. The Protocol provides structural typing. Runtime isolation requires separate controls.
- Exercise the port with a deterministic fake in tests. Await it through a variable typed as `GroundedAnswerGenerator` and assert that it receives the question and excerpts unchanged and returns the configured candidate on repeated calls. This verifies the contract and structural typing. Production AI behavior requires a future implementation and evaluation.

## Scope and behavior preservation

- Keep the existing public routes, status codes, response and error shapes, and OpenAPI contracts. Preserve field types, defaults, validator order and error messages. Preserve accepted text exactly, including whitespace, and retain the existing treatment of UTF-8, unpaired surrogates, U+0000, null and empty `source_url`.
- Preserve SQL, the database schema, PostgreSQL-generated values, connection lifecycle and cleanup semantics, migration behavior, and health and startup independence from PostgreSQL.
- Add two Import Linter `forbidden` contracts with `root_package = "app"` and `include_external_packages = true`. `domain-isolation` forbids `app.*`, `asyncpg`, `fastapi`, `httpx2`, `pydantic`, `pydantic_settings`, `starlette` and `uvicorn` from `app.domain`. `persistence-independence` forbids `app.main`, `app.routers`, `app.schemas`, `app.services`, `fastapi` and `starlette` from `app.database`. Enforce direct and indirect imports visible in the static graph with no exemptions. The named external-package denylist does not enforce a universal standard-library-only restriction. Review new SDK imports when an adapter is introduced.
- Document C1 and C2 as lightweight Mermaid diagrams with implemented and planned elements marked. Use the C3-style view as a backend dependency diagram for discussion. In the approved ADR, distinguish the isolated domain core from the PostgreSQL-dependent service layer and include Decision Drivers and Confirmation.
- Exclude production AI calls, provider SDKs, embeddings, RAG, Dual LLM, autonomous agents, new HTTP endpoints, repository protocols, `create_app`, connection pooling and a broader Ports and Adapters migration. Threat modeling, SAST and security guardrails belong to KM-008. Unified verification and Git hooks belong to KM-009.

## Expected changed files

- Specification and dependency resolution phase — this specification, `backend/pyproject.toml` and `backend/uv.lock`.
- Implementation phase — `backend/app/domain/{__init__,documents,grounded_answers}.py`, `backend/app/schemas/documents.py`, `backend/tests/test_domain_documents.py` and `backend/tests/test_grounded_answers.py`. Add the import contracts to `backend/pyproject.toml`.
- Documentation phase — `docs/architecture/overview.md`, `docs/adr/0001-architecture-and-ai-boundary.md`, `README.md` and `AGENTS.md`.

## Acceptance criteria and verification

1. Add focused unit tests that call the rules directly. Cover nonblank text, empty and whitespace-only input, exact Unicode and whitespace preservation, `None` and empty strings for the encoding rule, NUL and unpaired surrogates, and existing error messages.
2. Pass the fake adapter contract test and mypy. Preserve existing HTTP, property-based and PostgreSQL test coverage. Compare existing OpenAPI routes and schemas before and after the extraction.
3. Run the existing backend pytest checks with Hypothesis statistics, Ruff lint and format checks, and mypy. Run the full PostgreSQL marker suite per the README with an explicit disposable instance. Use a test checkout without a real `.env`.
4. Run `uv run --locked --directory backend lint-imports --no-cache` after installation is approved. Expect both contracts to pass. In an isolated temporary directory, copy only the backend `app` package and `pyproject.toml`, run the installed linter by absolute path from that directory, clear inherited `PYTHONPATH`, and verify that `app` resolves to the copy before the experiment. Keep the main checkout outside the import path.
5. In that copy, independently verify rejection of `import asyncpg` from `app.domain.documents`, rejection of `import app.core.config` from the same module through `app.*`, and rejection of the transitive path from `app.database` after adding `import app.schemas.health` to `app.core.config`. Verify acceptance of `import app.domain.grounded_answers` from `app.domain.documents`. Restore the copy after each case, confirm each failure names the intended contract and chain, and confirm both contracts pass after restoration.
6. Review the final diff, relative links and diagrams, and report actual check results. Record the ADR as `Accepted` when creating it under the approved implementation scope.

## Dependency Approval Gate

The approved candidate is `import-linter==2.17` in the dev group without extras. It provides the static import graph and contract checks. Review the distribution against its [official documentation](https://import-linter.readthedocs.io/en/stable/), [canonical release](https://github.com/import-linter/import-linter/releases/tag/v2.17) and [PyPI release metadata](https://pypi.org/project/import-linter/2.17/).

Use the existing PyPI source, preserve existing pins and resolve the lock with source builds and Python downloads disabled. Report all added or changed versions, sources, provenance, licenses, Python 3.14 compatibility, published security information and runtime changes. A lack of advisories leaves residual supply-chain risk. Stop if resolution requires a source build or an unexpected package source. Installation, environment synchronization and implementation each require further explicit approval.
