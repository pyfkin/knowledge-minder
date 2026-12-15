import re
from collections.abc import Awaitable, Callable
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.domain.grounded_answers import (
    UUID_PATTERN,
    DocumentExcerpt,
    SourceOffer,
    SourceRetrievalFailed,
    ToolCallProposal,
    ToolError,
    decode_strict_json,
)


class _Arguments(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)
    document_id: str


async def execute_tool(
    proposal: ToolCallProposal,
    offers: tuple[SourceOffer, ...],
    read_excerpt: Callable[[UUID, int], Awaitable[DocumentExcerpt | None]],
) -> DocumentExcerpt | ToolError:
    handlers = {"get_source_excerpt": read_excerpt}
    handler = handlers.get(proposal.name)
    if handler is None:
        return ToolError("unknown_tool")
    try:
        args = _Arguments.model_validate(decode_strict_json(proposal.arguments_json))
    except ValueError, RecursionError:
        return ToolError("invalid_arguments")
    if not re.fullmatch(UUID_PATTERN, args.document_id):
        return ToolError("invalid_arguments")
    selected = UUID(args.document_id)
    if selected not in {offer.document_id for offer in offers}:
        return ToolError("source_not_allowed")
    result = await handler(selected, 512)
    if result is None:
        return ToolError("source_unavailable")
    if result.document_id != selected:
        raise SourceRetrievalFailed("unexpected_source")
    return result
