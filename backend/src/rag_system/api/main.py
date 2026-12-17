from fastapi import FastAPI

from rag_system.api.documents import router as documents_router
from rag_system.api.query import router as query_router
from rag_system.api.routes import router
from rag_system.config import get_settings

app = FastAPI(title=get_settings().app_name, version="0.1.0")
app.include_router(router)
app.include_router(documents_router)
app.include_router(query_router)
