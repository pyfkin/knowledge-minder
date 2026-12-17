import argparse
import asyncio
import sys
from contextlib import AsyncExitStack
from functools import partial
from typing import NoReturn
from uuid import UUID

import httpx2
from pydantic import ValidationError
from pydantic_settings import SettingsError

from app.adapters.embeddings import OllamaEmbeddingAdapter, make_embedding_http_client
from app.adapters.request_execution import RequestExecutionController, RequestPolicy
from app.core.config import DatabaseSettings, load_embedding_settings
from app.database.documents import document_connection
from app.database.indexes import IndexingError, IndexRepository
from app.domain.grounded_answers import AnswerConfigurationInvalid, GroundedAnswerError
from app.domain.retrieval import Embeddings, Purpose
from app.services.indexing import index_document


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        super().error("Specify either --document-id UUID or --all.")


class _LazyEmbedder:
    def __init__(self, resources: AsyncExitStack) -> None:
        self._resources = resources
        self._client: httpx2.AsyncClient | None = None

    async def embed(self, *, texts: tuple[str, ...], purpose: Purpose) -> Embeddings:
        if self._client is None:
            self._client = await self._resources.enter_async_context(
                make_embedding_http_client(load_embedding_settings())
            )
        execution = RequestExecutionController(
            RequestPolicy(), max_attempts=4, outstanding=2
        )
        adapter = OllamaEmbeddingAdapter(client=self._client, execution=execution)
        return await execution.run(partial(adapter.embed, texts=texts, purpose=purpose))


async def _run(document_id: UUID | None) -> int:
    counts = dict.fromkeys(("indexed", "skipped", "failed"), 0)
    command_failed = False
    try:
        try:
            settings = DatabaseSettings()
        except ValidationError, SettingsError, OSError, UnicodeError:
            raise IndexingError("invalid_database_configuration") from None
        repository = IndexRepository(partial(document_connection, settings))
        ids = await repository.document_ids() if document_id is None else (document_id,)
        async with AsyncExitStack() as resources:
            embedder = _LazyEmbedder(resources)
            for selected in ids:
                try:
                    outcome = await index_document(selected, repository, embedder)
                except AnswerConfigurationInvalid:
                    raise
                except IndexingError as error:
                    counts["failed"] += 1
                    print(str(error), file=sys.stderr)
                except GroundedAnswerError as error:
                    counts["failed"] += 1
                    print(type(error).__name__, file=sys.stderr)
                else:
                    counts[outcome] += 1
    except IndexingError as error:
        command_failed = True
        print(str(error), file=sys.stderr)
    except AnswerConfigurationInvalid:
        command_failed = True
        print("invalid_embedding_configuration", file=sys.stderr)
    print(" ".join(f"{key}={value}" for key, value in counts.items()))
    return int(command_failed or counts["failed"] > 0)


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(
        description="Index existing Knowledge Minder documents.", allow_abbrev=False
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--document-id", type=UUID, metavar="UUID")
    modes.add_argument("--all", action="store_true")
    options = parser.parse_args(argv)
    try:
        return asyncio.run(_run(options.document_id))
    except KeyboardInterrupt:
        print("indexing_interrupted", file=sys.stderr)
        return 130
    except Exception:  # noqa: BLE001 - Redact exceptions at the CLI boundary.
        print("indexing_command_failed", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
