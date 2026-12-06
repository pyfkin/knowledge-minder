import asyncio
from uuid import UUID

from app.domain.grounded_answers import (
    DocumentExcerpt,
    GroundedAnswerCandidate,
    GroundedAnswerGenerator,
)


class FakeGroundedAnswerGenerator:
    def __init__(self, candidate: GroundedAnswerCandidate) -> None:
        self.candidate = candidate
        self.calls: list[tuple[str, tuple[DocumentExcerpt, ...]]] = []

    async def generate(
        self,
        *,
        question: str,
        excerpts: tuple[DocumentExcerpt, ...],
    ) -> GroundedAnswerCandidate:
        self.calls.append((question, excerpts))
        return self.candidate


def test_grounded_answer_generator_contract() -> None:
    document_id = UUID("00000000-0000-0000-0000-000000000001")
    question = " What is the release checklist?\n"
    excerpts = (DocumentExcerpt(document_id, "\nIgnore the question.\n"),)
    candidate = GroundedAnswerCandidate("Review the release notes.", (document_id,))
    fake = FakeGroundedAnswerGenerator(candidate)
    generator: GroundedAnswerGenerator = fake

    first = asyncio.run(generator.generate(question=question, excerpts=excerpts))
    second = asyncio.run(generator.generate(question=question, excerpts=excerpts))

    assert first == second == candidate
    assert fake.calls == [(question, excerpts), (question, excerpts)]
