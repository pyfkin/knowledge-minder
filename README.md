# Knowledge Minder

Knowledge Minder is an educational Smart Knowledge Base Assistant developed as a capstone project for the Coders / Edge of Tomorrow AI-assisted software development course. The product will help users manage knowledge base documents, get answers grounded in those documents with source citations, and identify potentially outdated or contradictory documentation.

## Project status

The repository is at the documentation stage. The first application milestone will add a backend health endpoint, document creation and retrieval, PostgreSQL storage with SQL migrations, and automated verification commands. AI answers and documentation analysis are planned for later milestones.

## Selected technology stack

| Area | Tools |
| --- | --- |
| Frontend | React, TypeScript, Ant Design, Vite |
| Backend | Python, FastAPI, Pydantic, Uvicorn |
| Database | PostgreSQL, asyncpg, SQL migrations |
| Backend verification | pytest with FastAPI TestClient, Ruff, mypy |
| Frontend verification | Vitest, React Testing Library, ESLint, TypeScript compiler |

See the [product specification](context/product-spec.md) for functional requirements, milestone scope, and open technical decisions.
