from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from rag_system.api.documents import router as documents_router
from rag_system.api.query import router as query_router
from rag_system.api.routes import router
from rag_system.config import get_settings

app = FastAPI(title=get_settings().app_name, version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Session-Token"],
)
app.include_router(router)
app.include_router(documents_router)
app.include_router(query_router)
