import math

import httpx2

from app.adapters.ollama import OllamaTransport, _http_client, _json_bytes
from app.core.config import EmbeddingSettings
from app.domain.grounded_answers import (
    AnswerConfigurationInvalid,
    AnswerInputTooLarge,
    ProviderProtocolError,
)
from app.domain.retrieval import ACTIVE_PROFILE, Embeddings, Purpose


def make_embedding_http_client(
    settings: EmbeddingSettings, *, transport: httpx2.AsyncBaseTransport | None = None
) -> httpx2.AsyncClient:
    return _http_client(settings.base_url, transport)


def _verify_identity(inventory: object) -> None:
    if not isinstance(inventory, dict) or not isinstance(inventory.get("models"), list):
        raise ProviderProtocolError("invalid_inventory")
    matches = []
    for item in inventory["models"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise ProviderProtocolError("invalid_inventory_entry")
        if item["name"] == ACTIVE_PROFILE.model:
            matches.append(item)
    if len(matches) != 1:
        raise AnswerConfigurationInvalid("model_unavailable")
    digest = matches[0].get("digest")
    details = matches[0].get("details", {})
    if not isinstance(details, dict) or (
        digest is not None and not isinstance(digest, str)
    ):
        raise ProviderProtocolError("invalid_metadata")
    if "quantization_level" in details and not isinstance(
        details["quantization_level"], str
    ):
        raise ProviderProtocolError("invalid_quantization")
    if (
        not digest
        or digest.removeprefix("sha256:") != ACTIVE_PROFILE.digest
        or details.get("quantization_level") != "Q8_0"
    ):
        raise AnswerConfigurationInvalid("model_mismatch")


def _vector(raw: object) -> tuple[float, ...]:
    if not isinstance(raw, list) or len(raw) != ACTIVE_PROFILE.dimensions:
        raise ProviderProtocolError("invalid_dimensions")
    if any(type(x) not in (int, float) for x in raw):
        raise ProviderProtocolError("invalid_component")
    try:
        vector = tuple(float(x) for x in raw)
    except OverflowError:
        raise ProviderProtocolError("invalid_component") from None
    if not 0.999 <= math.hypot(*vector) <= 1.001:
        raise ProviderProtocolError("invalid_norm")
    return vector


class OllamaEmbeddingAdapter(OllamaTransport):
    async def embed(self, *, texts: tuple[str, ...], purpose: Purpose) -> Embeddings:
        inputs = ACTIVE_PROFILE.inputs(texts, purpose)
        body = _json_bytes(
            {"model": ACTIVE_PROFILE.model, "input": inputs, "truncate": False}
        )
        if len(body) > 24576:
            raise AnswerInputTooLarge("embedding_body_too_large")
        _verify_identity(await self._request("api/tags", None, 524288))
        result = await self._request("api/embed", body, 131072)
        if not isinstance(result, dict) or result.get("model") != ACTIVE_PROFILE.model:
            raise ProviderProtocolError("invalid_response_model")
        vectors = result.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(inputs):
            raise ProviderProtocolError("invalid_embedding_count")
        return tuple(_vector(vector) for vector in vectors)
