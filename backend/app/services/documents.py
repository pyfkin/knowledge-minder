from uuid import UUID

from app.core.config import DatabaseSettings
from app.database.documents import insert_document, select_document
from app.schemas.documents import DocumentCreate, DocumentResponse


async def create_document(document: DocumentCreate) -> DocumentResponse:
    record = await insert_document(
        DatabaseSettings(), document.title, document.content, document.source_url
    )
    return DocumentResponse.model_validate(record)


async def get_document(document_id: UUID) -> DocumentResponse | None:
    record = await select_document(DatabaseSettings(), document_id)
    if record is None:
        return None
    return DocumentResponse.model_validate(record)
