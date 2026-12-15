import asyncio
from dataclasses import FrozenInstanceError, replace
from uuid import UUID

import pytest

from app.domain.grounded_answers import (
    DocumentExcerpt,
    GroundedAnswerCandidate,
    GroundedAnswerContext,
    GroundedAnswerGenerator,
    GroundedAnswerValidationError,
    GroundedSourcePlanner,
    SourceOffer,
    SourcePlanningContext,
    ToolCallProposal,
    ToolError,
    ToolExchange,
    validate_grounded_answer,
)

ID = UUID(int=1)
CONTEXT = GroundedAnswerContext(" Question? ", (DocumentExcerpt(ID, " Evidence. "),))
ANSWER = GroundedAnswerCandidate("answered", " Yes. ", (ID,), " Evidence. ", ())


class FakeGroundedAnswerGenerator:
    def __init__(self, candidate: GroundedAnswerCandidate) -> None:
        self.candidate = candidate
        self.calls: list[GroundedAnswerContext] = []

    async def generate(
        self, *, context: GroundedAnswerContext
    ) -> GroundedAnswerCandidate:
        self.calls.append(context)
        return self.candidate


def test_grounded_answer_generator_contract() -> None:
    fake = FakeGroundedAnswerGenerator(ANSWER)
    generator: GroundedAnswerGenerator = fake
    for _ in range(2):
        result = asyncio.run(generator.generate(context=CONTEXT))
        assert result == ANSWER
        validate_grounded_answer(result, context=CONTEXT)
    assert fake.calls == [CONTEXT, CONTEXT]
    with pytest.raises(FrozenInstanceError):
        setattr(CONTEXT, "question", "changed")  # noqa: B010
    assert isinstance(CONTEXT.excerpts, tuple)


def test_domain_accepts_both_statuses_and_exact_text_limits() -> None:
    validate_grounded_answer(
        replace(ANSWER, text="é" * 1600, reasoning="é" * 400), context=CONTEXT
    )
    validate_grounded_answer(
        GroundedAnswerCandidate(
            "insufficient_evidence", "Unknown", (), "No source", ("é" * 200,) * 3
        ),
        context=CONTEXT,
    )


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"cited_document_ids": (ID, ID)}, "invalid_citations"),
        ({"cited_document_ids": (UUID(int=2),)}, "invalid_citations"),
        ({"cited_document_ids": ()}, "invalid_invariants"),
        ({"missing_information": ("Date",)}, "invalid_invariants"),
        (
            {"status": "insufficient_evidence", "missing_information": ("Date",)},
            "invalid_invariants",
        ),
        (
            {"status": "insufficient_evidence", "cited_document_ids": ()},
            "invalid_invariants",
        ),
        ({"text": "é" * 1601}, "invalid_invariants"),
        ({"reasoning": "x" * 401}, "invalid_invariants"),
        ({"text": " \t"}, "invalid_invariants"),
        ({"reasoning": "\x00"}, "invalid_invariants"),
        ({"text": "\ud800"}, "invalid_invariants"),
    ],
)
def test_domain_rejects_invalid_candidate(updates: dict, reason: str) -> None:
    with pytest.raises(GroundedAnswerValidationError, match=reason):
        validate_grounded_answer(replace(ANSWER, **updates), context=CONTEXT)


def test_immutable_planning_contract() -> None:
    offer = SourceOffer(UUID(int=2), "Calendar")
    context = SourcePlanningContext(CONTEXT.question, CONTEXT.excerpts, (offer,))
    call = ToolCallProposal("a", "unknown", "{}")
    error = ToolError("unknown_tool")
    exchange = ToolExchange(call, error)

    class Planner:
        async def select_source(
            self, *, context: SourcePlanningContext
        ) -> ToolCallProposal:
            assert context.offers == (offer,)
            return call

    planner: GroundedSourcePlanner = Planner()
    assert asyncio.run(planner.select_source(context=context)) == call
    assert CONTEXT.tool_exchange is None
    for value in (context, offer, call, error, exchange):
        with pytest.raises(FrozenInstanceError):
            setattr(value, next(iter(vars(value))), True)
