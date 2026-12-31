import json
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from threading import Lock
from time import monotonic

from app.adapters.ollama import OllamaRagAnswerGenerator
from app.core.config import LLMSettings
from app.core.guardrails import contains_sensitive
from app.domain.rag_answers import RagAnswer, RagContext
from app.domain.retrieval import SearchQuery

_KEY_VERSION = 1
# Bump when eligibility or guard rules change without changing the model request.
_GUARDRAIL_VERSION = 1


class ExactRagCache:
    def __init__(
        self,
        tenant_id: str,
        *,
        capacity: int = 128,
        ttl: float = 60,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._tenant_id = tenant_id
        self._capacity = capacity
        self._ttl = ttl
        self._clock = clock
        self._entries: OrderedDict[bytes, tuple[float, RagAnswer]] = OrderedDict()
        self._lock = Lock()

    def key(
        self,
        query: SearchQuery,
        context: RagContext,
        settings: LLMSettings,
        max_tokens: int,
    ) -> bytes | None:
        if settings.model_revision is None or contains_sensitive(context.question):
            return None
        if any(
            contains_sensitive(chunk.context_header)
            or contains_sensitive(chunk.content)
            for chunk in context.chunks
        ):
            return None
        # The canonical body covers exact question and ordered disclosed chunk
        # bytes, system prompt, response schema and all generation settings.
        body = OllamaRagAnswerGenerator.request_body(
            context, model=settings.model, max_tokens=max_tokens
        )
        identity = (
            _KEY_VERSION,
            _GUARDRAIL_VERSION,
            self._tenant_id,
            query.service_name,
            query.profile_hash,
            sorted(str(document_id) for document_id in query.document_ids),
            settings.base_url,
            settings.model_revision,
            tuple(
                (str(chunk.chunk_id), str(chunk.document_id))
                for chunk in context.chunks
            ),
            body.decode(),
        )
        return sha256(json.dumps(identity, separators=(",", ":")).encode()).digest()

    def lookup(self, key: bytes) -> RagAnswer | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires, answer = entry
            if expires <= self._clock():
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return answer

    def discard(self, key: bytes, answer: RagAnswer) -> None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry[1] is answer:
                del self._entries[key]

    def insert(self, key: bytes, answer: RagAnswer) -> None:
        with self._lock:
            now = self._clock()
            expired = [key for key, entry in self._entries.items() if entry[0] <= now]
            for expired_key in expired:
                del self._entries[expired_key]
            if key in self._entries:
                return
            if len(self._entries) >= self._capacity:
                self._entries.popitem(last=False)
            self._entries[key] = (now + self._ttl, answer)


@dataclass(slots=True)
class RagCacheAccess:
    cache: ExactRagCache
    pending: tuple[bytes, RagAnswer] | None = None
    hit: bool = False
