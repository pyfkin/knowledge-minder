from collections.abc import Awaitable, Callable
from enum import StrEnum
from uuid import UUID

from app.adapters.admission import ProviderSession, production_session
from app.adapters.ollama import (
    OllamaGroundedAnswerGenerator,
    OllamaGroundedSourcePlanner,
    local_billing_route,
    make_llm_http_client,
)
from app.adapters.request_execution import RequestExecutionController, RequestPolicy
from app.core.config import load_llm_settings, load_trace_settings
from app.core.guardrails import blocks_instruction, untrusted_text
from app.core.telemetry import span
from app.database.documents import select_document_excerpt, select_source_offers
from app.domain.documents import require_nonblank, require_valid_text
from app.domain.grounded_answers import (
    AnswerInputInvalid,
    AnswerInputTooLarge,
    DocumentExcerpt,
    GroundedAnswerCandidate,
    GroundedAnswerContext,
    PrimarySourceNotFound,
    SourceOffer,
    SourcePlanningContext,
    SourceRetrievalFailed,
    ToolError,
    ToolExchange,
)
from app.services.source_tools import execute_tool


class AnswerControl:
    """Request-local access to the active workflow for a cancelling caller."""

    def __init__(
        self,
        on_start: Callable[[float], None],
        *,
        session: ProviderSession | None = None,
    ) -> None:
        self.on_start = on_start
        self.session = session
        self.execution: RequestExecutionController | None = None

    def stop_for_cleanup(self) -> None:
        if self.execution is not None:
            self.execution.stop_for_cleanup()

    def check_deadline(self) -> None:
        if self.execution is not None:
            self.execution.remaining()


class Progress(StrEnum):
    PREPARING = "preparing"
    RETRIEVING = "retrieving"
    PLANNING = "planning"
    TOOL_STARTED = "tool_started"
    TOOL_SUCCESS = "success"
    TOOL_UNAVAILABLE = "unavailable"
    GENERATING = "generating"


type ProgressCallback = Callable[[Progress], Awaitable[None]]


def _validate_text(text: str) -> None:
    if not isinstance(text, str):
        raise AnswerInputInvalid("invalid_text")
    try:
        require_valid_text(require_nonblank(text))
    except ValueError:
        raise AnswerInputInvalid("invalid_text") from None


def _prefix(text: str, limit: int) -> str:
    try:
        require_valid_text(text)
    except ValueError:
        raise AnswerInputInvalid("invalid_text") from None
    encoded = text.encode()[:limit]
    try:
        text = encoded.decode()
    except UnicodeDecodeError as exc:
        # The validated text was cut inside its last code point.
        text = encoded[: exc.start].decode()
    return text


def _fit(
    source: DocumentExcerpt, limit: int, fits: Callable[[DocumentExcerpt], bool]
) -> DocumentExcerpt:
    _validate_text(source.text)
    text = _prefix(untrusted_text(source.text), limit)
    _validate_text(text)
    # Each complete code point adds bytes, including any nested JSON escaping.
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if fits(DocumentExcerpt(source.document_id, text[:mid])):
            low = mid
        else:
            high = mid - 1
    if not text[:low].strip():
        raise AnswerInputTooLarge("required_evidence_does_not_fit")
    return DocumentExcerpt(source.document_id, text[:low])


async def answer_question(
    *,
    question: str,
    primary_document_id: UUID,
    additional_document_ids: tuple[UUID, ...] = (),
    on_progress: ProgressCallback | None = None,
    control: AnswerControl | None = None,
) -> GroundedAnswerCandidate:
    settings = load_llm_settings()
    policy = RequestPolicy(timeout_seconds=settings.timeout_seconds)
    session = control.session if control is not None else None
    execution = RequestExecutionController(
        policy,
        max_attempts=4,
        session=session or production_session(load_trace_settings()),
        output_limit=1536,
        planning_output_limit=1664,
    )
    async with make_llm_http_client(settings) as client:
        generator = OllamaGroundedAnswerGenerator(
            settings=settings, client=client, execution=execution
        )
        planner = OllamaGroundedSourcePlanner(
            settings=settings, client=client, execution=execution
        )

        async def report(stage: Progress) -> None:
            if on_progress is not None:
                execution.remaining()
                await on_progress(stage)
                execution.remaining()

        async def run() -> GroundedAnswerCandidate:
            await report(Progress.PREPARING)
            context = await _prepare(
                question,
                primary_document_id,
                additional_document_ids,
                execution,
                planner,
                generator,
                report,
                local=local_billing_route(client),
            )
            await report(Progress.GENERATING)
            return await generator.generate(context=context)

        if control is not None:
            control.execution = execution
        try:
            return await execution.run(
                run, on_start=control.on_start if control else None
            )
        finally:
            if control is not None:
                control.execution = None


async def _prepare(
    question: str,
    primary_id: UUID,
    additional: tuple[UUID, ...],
    execution: RequestExecutionController,
    planner: OllamaGroundedSourcePlanner,
    generator: OllamaGroundedAnswerGenerator,
    report: ProgressCallback,
    *,
    local: bool,
) -> GroundedAnswerContext:
    policy = execution.policy
    _validate_text(question)
    if not isinstance(additional, tuple):
        raise AnswerInputInvalid("invalid_sources")
    if len(additional) > 5 or len(question.encode()) > policy.max_question_bytes:
        raise AnswerInputTooLarge("input_limits_exceeded")
    if blocks_instruction(question):
        raise AnswerInputInvalid("direct_instruction")
    if any(not isinstance(item, UUID) for item in (primary_id, *additional)):
        raise AnswerInputInvalid("invalid_document_id")
    ids = tuple(dict.fromkeys(item for item in additional if item != primary_id))
    execution.require_generation_capacity(local=local)
    with span("source.read"):
        primary = await select_document_excerpt(primary_id, policy.max_excerpt_bytes)
    execution.remaining()
    if primary is None:
        raise PrimarySourceNotFound("primary_not_found")
    if primary.document_id != primary_id:
        raise SourceRetrievalFailed("unexpected_primary")
    rows = await select_source_offers(ids) if ids else ()
    execution.remaining()
    titles = {row.document_id: row.title for row in rows}
    offers = tuple(
        SourceOffer(item, _prefix(untrusted_text(titles[item]), 128))
        for item in ids
        if item in titles
    )

    def fits(item: DocumentExcerpt) -> bool:
        return generator.fits(GroundedAnswerContext(question, (item,))) and (
            not offers or planner.fits(SourcePlanningContext(question, (item,), offers))
        )

    initial = (_fit(primary, policy.max_excerpt_bytes, fits),)
    direct = GroundedAnswerContext(question, initial)
    if not offers:
        return direct
    planning = SourcePlanningContext(question, initial, offers)
    execution.enable_planning()
    await report(Progress.PLANNING)
    proposal = await planner.select_source(context=planning)
    if proposal is None:
        return direct
    execution.remaining()

    async def read(document_id: UUID, limit: int) -> DocumentExcerpt | None:
        await report(Progress.TOOL_STARTED)
        with span("tool.call") as tool:
            tool.tool_name = "get_source_excerpt"
            excerpt = await select_document_excerpt(document_id, limit)
            if excerpt is None:
                tool.status = "failed"
            return excerpt

    result = await execute_tool(proposal, offers, read)
    execution.remaining()
    if isinstance(result, ToolError):
        if result.code == "source_unavailable":
            await report(Progress.TOOL_UNAVAILABLE)
        return GroundedAnswerContext(question, initial, ToolExchange(proposal, result))

    def continuation(item: DocumentExcerpt) -> GroundedAnswerContext:
        return GroundedAnswerContext(
            question, (*initial, item), ToolExchange(proposal, item)
        )

    remaining = policy.max_total_excerpt_bytes - len(initial[0].text.encode())
    selected = _fit(
        result, min(512, remaining), lambda item: generator.fits(continuation(item))
    )
    await report(Progress.TOOL_SUCCESS)
    return continuation(selected)
