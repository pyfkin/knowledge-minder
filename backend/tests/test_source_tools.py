import asyncio
import json
from uuid import UUID

import pytest

from app.domain.grounded_answers import (
    DocumentExcerpt,
    SourceOffer,
    SourceRetrievalFailed,
    ToolCallProposal,
    ToolError,
)
from app.services.source_tools import execute_tool

ID = UUID("abcdefab-0123-4567-89ab-0123456789ab")
OFFERS = (SourceOffer(ID, "Title"),)
NAME = "get_source_excerpt"


@pytest.mark.parametrize(
    "args",
    [
        "{",
        "{}",
        "[]",
        "null",
        '{"document_id":NaN}',
        '{"document_id":"bad","document_id":"' + str(ID) + '"}',
        json.dumps({"document_id": str(ID), "extra": True}),
        *(
            json.dumps({"document_id": v})
            for v in (
                1,
                False,
                None,
                [1],
                {"nested": 1},
                ID.hex,
                "{" + str(ID) + "}",
                str(ID) + "\n",
                " " + str(ID),
                "invalid",
            )
        ),
    ],
)
def test_invalid_arguments_never_read(args: str) -> None:
    async def forbidden(item: UUID, limit: int) -> DocumentExcerpt:
        pytest.fail("unexpected read")

    proposal = ToolCallProposal("a", NAME, args)
    assert asyncio.run(execute_tool(proposal, OFFERS, forbidden)) == ToolError(
        "invalid_arguments"
    )


def test_uppercase_and_exact_read_identity() -> None:
    calls = []

    async def read(item: UUID, limit: int) -> DocumentExcerpt:
        calls.append((item, limit))
        return DocumentExcerpt(UUID(int=3), "other")

    proposal = ToolCallProposal("a", NAME, json.dumps({"document_id": str(ID).upper()}))
    with pytest.raises(SourceRetrievalFailed):
        asyncio.run(execute_tool(proposal, OFFERS, read))
    assert calls == [(ID, 512)]
