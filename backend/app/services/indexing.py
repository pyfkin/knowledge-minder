import math
from typing import Literal
from uuid import UUID

from app.database.indexes import (
    IndexChunk,
    IndexIdentity,
    IndexingError,
    IndexRepository,
)
from app.domain.chunking import split_document
from app.domain.grounded_answers import ProviderProtocolError
from app.domain.retrieval import ACTIVE_PROFILE, EmbeddingPort, content_hash

type IndexOutcome = Literal["indexed", "skipped"]


async def index_document(
    document_id: UUID, repository: IndexRepository, embedder: EmbeddingPort
) -> IndexOutcome:
    source = await repository.read(document_id)
    profile = ACTIVE_PROFILE
    try:
        digest = content_hash(source.content)
        identity = IndexIdentity(
            digest,
            profile.profile_hash,
            profile.index_fingerprint(source.title, digest),
        )
        if source.index and source.index.complete and source.index.identity == identity:
            return "skipped"
        chunks = split_document(source.title, source.content, profile)
        texts = tuple(
            profile.format_document(chunk.header, chunk.body) for chunk in chunks
        )
    except ValueError:
        raise IndexingError("invalid_preprocessing") from None

    prepared = []
    for offset in range(0, len(chunks), 4):
        batch = texts[offset : offset + 4]
        vectors = await embedder.embed(texts=batch, purpose="document")
        if len(vectors) != len(batch):
            raise ProviderProtocolError("invalid_embedding_count")
        for chunk, vector in zip(chunks[offset : offset + 4], vectors, strict=True):
            if (
                len(vector) != profile.dimensions
                or any(
                    type(value) is not float or not math.isfinite(value)
                    for value in vector
                )
                or not 0.999 <= math.hypot(*vector) <= 1.001
            ):
                raise ProviderProtocolError("invalid_embedding")
            prepared.append(
                IndexChunk(chunk.header, chunk.body, content_hash(chunk.body), vector)
            )
    published = await repository.publish(document_id, source, identity, tuple(prepared))
    return "indexed" if published else "skipped"
