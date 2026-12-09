from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.core.logging_config import configure_logging
from app.api.routes import router
from app.services.bm25_store import get_bm25_store
from app.services.embeddings import get_embedding_service

settings = get_settings()
configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_embedding_service()
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Experimental Egyptian legal-assistance RAG API. Not legal advice.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix=settings.api_prefix, tags=["chat"])


@app.get("/health")
def health():
    bm25 = get_bm25_store()
    return {
        "status": "ok",
        "service": settings.app_name,
        "retrieval_strategy": settings.retrieval_strategy,
        "bm25_available": bm25.available,
        "bm25_chunks": len(bm25.documents),
        "bm25_load_error": bm25.load_error,
    }
