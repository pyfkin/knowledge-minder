import logging
from collections.abc import Callable, Coroutine
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from app.schemas.documents import DocumentCreate, DocumentResponse
from app.services import documents

logger = logging.getLogger(__name__)
INTERNAL_ERROR = {"description": "Internal server error"}


class DocumentRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as error:
                try:
                    return await request_validation_exception_handler(request, error)
                except TypeError, ValueError:
                    # The error input or context can contain NaN or invalid Unicode.
                    detail = [
                        {key: item[key] for key in ("loc", "type", "msg")}
                        for item in error.errors()
                    ]
                    return JSONResponse(status_code=422, content={"detail": detail})

        return handle


router = APIRouter(
    prefix="/api/v1/documents", tags=["documents"], route_class=DocumentRoute
)


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    max_body_size=1_048_576,
    responses={
        413: {
            "description": "Content Too Large",
            "content": {
                "text/plain": {
                    "schema": {"type": "string"},
                    "example": "Content Too Large",
                },
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {"detail": {"type": "string"}},
                        "required": ["detail"],
                    },
                    "example": {"detail": "Content Too Large"},
                },
            },
        },
        500: INTERNAL_ERROR,
    },
)
async def create_document(document: DocumentCreate) -> DocumentResponse:
    try:
        return await documents.create_document(document)
    except Exception:  # noqa: BLE001 - Keep operation details out of HTTP and logs.
        logger.error("Document creation failed.")
        raise HTTPException(500, "Internal server error") from None


@router.get(
    "/{id}",
    responses={404: {"description": "Document not found"}, 500: INTERNAL_ERROR},
)
async def get_document(id: UUID) -> DocumentResponse:
    try:
        document = await documents.get_document(id)
    except Exception:  # noqa: BLE001 - Keep operation details out of HTTP and logs.
        logger.error("Document retrieval failed.")
        raise HTTPException(500, "Internal server error") from None
    if document is None:
        raise HTTPException(404, "Document not found")
    return document
