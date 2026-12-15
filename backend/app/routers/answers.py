import asyncio
import json
import logging
from collections.abc import Callable, Coroutine
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from fastapi.sse import format_sse_event
from pydantic import BaseModel
from starlette.exceptions import HTTPException
from starlette.types import Message, Receive, Scope, Send

from app.domain import grounded_answers as domain
from app.schemas.answers import (
    AnswerError,
    AnswerRequest,
    FinalAnswer,
    Stage,
    ToolCompleted,
    ToolStarted,
)
from app.services import grounded_answers as service
from app.services.grounded_answers import Progress

logger = logging.getLogger(__name__)
SEND_TIMEOUT = 5.0
CLEANUP_GRACE = 5.0
ERRORS = {
    domain.PrimarySourceNotFound: "primary_source_not_found",
    domain.AnswerInputInvalid: "invalid_input",
    domain.AnswerInputTooLarge: "input_too_large",
    domain.SourceRetrievalFailed: "source_retrieval_failed",
    domain.AnswerConfigurationInvalid: "service_unavailable",
    domain.ProviderRequestFailed: "provider_failed",
    domain.ProviderBudgetExceeded: "provider_budget_exceeded",
    domain.ProviderProtocolError: "provider_protocol_error",
    domain.AnswerDeadlineExceeded: "deadline_exceeded",
    domain.AnswerRefused: "answer_refused",
    domain.AnswerTruncated: "answer_truncated",
    domain.ToolPolicyViolation: "tool_policy_violation",
    domain.AnswerValidationExhausted: "answer_validation_failed",
    domain.GroundedAnswerValidationError: "answer_validation_failed",
}
PROGRESS: dict[Progress, tuple[str, BaseModel]] = {
    Progress.PREPARING: ("progress", Stage(stage="preparing")),
    Progress.PLANNING: ("progress", Stage(stage="planning")),
    Progress.GENERATING: ("progress", Stage(stage="generating")),
    Progress.TOOL_STARTED: ("tool_started", ToolStarted()),
    Progress.TOOL_SUCCESS: ("tool_completed", ToolCompleted(outcome="success")),
    Progress.TOOL_UNAVAILABLE: ("tool_completed", ToolCompleted(outcome="unavailable")),
}


class AnswerHttpRequest(Request):
    async def json(self) -> object:
        # FastAPI reads the size-limited body before calling this method.
        raw = await self.body()
        try:
            return domain.decode_strict_json(raw)
        except UnicodeDecodeError:
            # Preserve the framework's body decoding failure (400).
            raise
        except ValueError:
            # FastAPI treats JSON syntax failures as validation errors (422).
            raise json.JSONDecodeError("invalid_json", "", 0) from None


class AnswerRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(AnswerHttpRequest(request.scope, request.receive))
            except RequestValidationError:
                return JSONResponse({"detail": "Invalid answer request"}, 422)
            except HTTPException as exc:
                if exc.status_code == 413:
                    raise
                if exc.status_code == 400:
                    return JSONResponse({"detail": "Invalid request body"}, 400)
                logger.error("answer_http_failure")
            except Exception:  # noqa: BLE001 - Sanitize unexpected preparation failures.
                logger.error("answer_preparation_failed")

            return JSONResponse({"detail": "Internal server error"}, 500)

        return handle


class DeliveryStopped(Exception):
    """The transport cannot safely accept another frame."""


def frame(event: str, payload: BaseModel) -> bytes:
    return format_sse_event(event=event, data_str=payload.model_dump_json())


class AnswerResponse(Response):
    media_type = "text/event-stream"

    def __init__(self, request: AnswerRequest):
        super().__init__(
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
        )
        del self.headers["content-length"]
        self.question = request.question
        self.primary = UUID(request.primary_document_id)
        self.additional = tuple(map(UUID, request.additional_document_ids))
        self.control = service.AnswerControl(self._watch_deadline)
        self.expired: asyncio.Future[float] = asyncio.get_running_loop().create_future()
        self.timer: asyncio.TimerHandle | None = None
        self.cleanup_until: float | None = None
        self.closed = False
        self.sending = False

    def _watch_deadline(self, deadline: float) -> None:
        def expire() -> None:
            # The controller cancels work. Keep listening while it unwinds so
            # a connected client can still receive a single deadline error.
            if self.cleanup_until is None:
                self.cleanup_until = deadline + CLEANUP_GRACE
                self.expired.set_result(self.cleanup_until)

        self.timer = asyncio.get_running_loop().call_at(deadline, expire)

    async def _deliver(
        self, send: Send, message: Message, *, terminal: bool = False
    ) -> None:
        if self.closed or self.sending:
            raise DeliveryStopped
        progress = message["type"] == "http.response.body" and not terminal
        if progress:
            self.control.check_deadline()
        self.sending = True
        self.closed = terminal
        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + SEND_TIMEOUT
            async with asyncio.timeout(SEND_TIMEOUT) as timeout:
                await send(message)
            if progress:
                # Check while delivery is still in flight, even if send cleared
                # cancellation or the event loop has yet to fire its timer.
                self.control.check_deadline()
            # A transport may return after catching cancellation internally.
            task = asyncio.current_task()
            if loop.time() >= deadline or timeout.expired():
                raise TimeoutError
            if (self.closed and not terminal) or (
                task is not None and task.cancelling()
            ):
                raise asyncio.CancelledError
        except asyncio.CancelledError:
            # The outer workflow deadline can translate this into an application error.
            self.closed = True
            raise
        except Exception:  # noqa: BLE001 - Any transport failure ends delivery.
            self.closed = True
            logger.warning("answer_send_failed")
            raise DeliveryStopped from None
        finally:
            self.sending = False

    async def _workflow(self, send: Send) -> None:
        async def progress(value: Progress) -> None:
            await self._deliver(
                send,
                {
                    "type": "http.response.body",
                    "body": frame(*PROGRESS[value]),
                    "more_body": True,
                },
            )

        try:
            await self._deliver(
                send,
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": self.raw_headers,
                },
            )
            try:
                result = await service.answer_question(
                    question=self.question,
                    primary_document_id=self.primary,
                    additional_document_ids=self.additional,
                    on_progress=progress,
                    control=self.control,
                )
                body = frame(
                    "final", FinalAnswer.model_validate(result, from_attributes=True)
                )
            except DeliveryStopped:
                raise
            except Exception as exc:  # noqa: BLE001 - Only public codes may cross this boundary.
                if self.closed:
                    return
                code = ERRORS.get(type(exc), "internal_error")
                if code == "internal_error":
                    logger.error("answer_workflow_failed")
                body = frame("error", AnswerError(code=code))
            finally:
                if self.timer is not None:
                    self.timer.cancel()
            await self._deliver(
                send,
                {"type": "http.response.body", "body": body, "more_body": False},
                terminal=True,
            )
        except DeliveryStopped:
            return

    async def _listen(self, receive: Receive, workflow: asyncio.Task[None]) -> None:
        try:
            while (await receive())["type"] != "http.disconnect":
                await asyncio.sleep(0)
        except Exception:  # noqa: BLE001 - Any receive failure ends the workflow.
            logger.warning("answer_receive_failed")
        self._stop(workflow)

    def _stop(self, workflow: asyncio.Task[None]) -> float:
        self.closed = True
        if self.cleanup_until is not None:
            # A deadline error may already be in flight when the peer leaves.
            if self.sending and not workflow.cancelling():
                workflow.cancel()
            return self.cleanup_until
        self.cleanup_until = asyncio.get_running_loop().time() + CLEANUP_GRACE
        self.control.stop_for_cleanup()
        if not workflow.done() and not workflow.cancelling():
            workflow.cancel()
        return self.cleanup_until

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with asyncio.TaskGroup() as group:
            workflow = group.create_task(self._workflow(send), name="answer-workflow")
            listener = group.create_task(
                self._listen(receive, workflow), name="answer-listener"
            )
            tasks = (workflow, listener)
            loop = asyncio.get_running_loop()
            try:
                await asyncio.wait(
                    (*tasks, self.expired), return_when=asyncio.FIRST_COMPLETED
                )
                if self.expired.done() and not any(task.done() for task in tasks):
                    await asyncio.wait(
                        tasks,
                        timeout=self.expired.result() - loop.time(),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
            finally:
                until = self._stop(workflow)
                if not listener.done() and not listener.cancelling():
                    listener.cancel()
                # Keep TaskGroup from issuing another cancel while resources
                # close. Repeated parent cancellation never renews this grace.
                interrupted = None
                while any(not task.done() for task in tasks):
                    remaining = until - loop.time()
                    if remaining <= 0:
                        logger.warning("answer_cleanup_timeout")
                        for task in tasks:
                            if not task.done():
                                task.cancel()
                        break
                    try:
                        await asyncio.wait(tasks, timeout=remaining)
                    except asyncio.CancelledError as exc:
                        interrupted = exc
                if interrupted is not None:
                    raise interrupted


def failure(detail: str) -> dict[str, Any]:
    return {
        "description": detail,
        "content": {
            "application/json": {
                "schema": {
                    "type": "object",
                    "required": ["detail"],
                    "properties": {"detail": {"type": "string", "const": detail}},
                },
                "example": {"detail": detail},
            }
        },
    }


router = APIRouter(route_class=AnswerRoute)


@router.post(
    "/api/v1/answers",
    status_code=200,
    max_body_size=8192,
    response_class=AnswerResponse,
    responses={
        200: {
            "description": "UTF-8 server-sent events",
            "content": {
                "text/event-stream": {
                    "schema": {"type": "string"},
                    "example": 'event: progress\ndata: {"stage":"preparing"}\n\nevent: error\ndata: {"code":"primary_source_not_found"}\n\n',
                }
            },
        },
        400: failure("Invalid request body"),
        413: {
            "description": "Content Too Large",
            "content": {
                "text/plain": {
                    "schema": {"type": "string"},
                    "example": "Content Too Large",
                },
                **failure("Content Too Large")["content"],
            },
        },
        422: failure("Invalid answer request"),
        500: failure("Internal server error"),
    },
)
async def answer(request: AnswerRequest) -> AnswerResponse:
    """Stream a grounded answer using a streaming POST client such as Fetch.

    Send application/json up to 8192 raw bytes. Each UTF-8 frame has an event
    line, one compact JSON data line and a blank line. Progress stages occur
    once in order, preparing, planning (only with offers), generating.
    Only authorized reads insert tool_started and tool_completed between
    planning and generating, with tool get_source_excerpt and completion
    outcome success or unavailable. A final event contains status (answered
    or insufficient_evidence), text, cited_document_ids (UUID array), reasoning
    and missing_information (string array). An error can end any prefix.
    EOF without a complete final or error is incomplete. Do not auto-resubmit.

    Error codes include primary_source_not_found, invalid_input, input_too_large, source_retrieval_failed, service_unavailable, provider_failed, provider_budget_exceeded, provider_protocol_error, deadline_exceeded, answer_refused, answer_truncated, tool_policy_violation, answer_validation_failed, internal_error.
    """
    return AnswerResponse(request)
