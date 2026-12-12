from fastapi import FastAPI

from app.routers.answers import router as answers_router
from app.routers.documents import router as documents_router
from app.routers.health import router as health_router

app = FastAPI(title="Knowledge Minder")
app.include_router(health_router)
app.include_router(documents_router)
app.include_router(answers_router)
