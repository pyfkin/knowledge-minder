from dataclasses import replace
from uuid import UUID

from app.core.config import LLMSettings
from app.domain.rag_answers import ChunkCitation, RagAnswer, RagContext
from app.domain.retrieval import ACTIVE_PROFILE, RetrievedChunk, SearchQuery
from app.services.rag_cache import ExactRagCache

DOCUMENT = UUID(int=1)
OTHER = UUID(int=2)
CHUNK = RetrievedChunk(UUID(int=3), DOCUMENT, 0, "heading", "body", 1.0)
SECOND = RetrievedChunk(UUID(int=4), DOCUMENT, 1, "other heading", "text", 0.5)
QUERY = SearchQuery("How?", "guides", (DOCUMENT, OTHER), ACTIVE_PROFILE.profile_hash)
CONTEXT = RagContext(QUERY.text, (CHUNK, SECOND))
ANSWER = RagAnswer(
    "Answer", (ChunkCitation(CHUNK.chunk_id, DOCUMENT),), False, "Why", ()
)


def test_cache_key_distinguishes_disclosure_identity_and_generation_settings() -> None:
    cache = ExactRagCache("tenant-one")
    settings = LLMSettings(_env_file=None, model_revision="model-r1")
    key = cache.key(QUERY, CONTEXT, settings, 768)
    assert key is not None
    reverse_scope = replace(QUERY, document_ids=(OTHER, DOCUMENT))
    assert cache.key(reverse_scope, CONTEXT, settings, 768) == key
    assert ExactRagCache("tenant-two").key(QUERY, CONTEXT, settings, 768) != key
    assert (
        cache.key(replace(QUERY, profile_hash="1" * 64), CONTEXT, settings, 768) != key
    )
    assert cache.key(QUERY, CONTEXT, settings, 767) != key
    changed_order = replace(CONTEXT, chunks=(SECOND, CHUNK))
    assert cache.key(QUERY, changed_order, settings, 768) != key
    changed_owner = replace(CONTEXT, chunks=(replace(CHUNK, document_id=OTHER), SECOND))
    assert cache.key(QUERY, changed_owner, settings, 768) != key
    identified = settings.model_copy(update={"model": "qwen3:8b-q4_K_M"})
    assert cache.key(QUERY, CONTEXT, identified, 768) != key
    unidentified = settings.model_copy(update={"model_revision": None})
    assert cache.key(QUERY, CONTEXT, unidentified, 768) is None


def test_cache_expiry_first_writer_and_lru() -> None:
    now = 0.0
    cache = ExactRagCache("tenant", capacity=2, ttl=60, clock=lambda: now)
    cache.insert(b"one", ANSWER)
    cache.insert(b"two", ANSWER)
    assert cache.lookup(b"one") is ANSWER
    cache.insert(b"three", ANSWER)
    assert cache.lookup(b"two") is None
    now = 59.0
    cache.insert(b"one", replace(ANSWER, answer="new"))
    assert cache.lookup(b"one") is ANSWER
    now = 60.0
    assert cache.lookup(b"one") is None
    assert cache.lookup(b"three") is None
