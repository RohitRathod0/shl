"""
app/main.py - FastAPI application factory and startup lifecycle.

Startup order:
  1. configure logging
  2. initialize retriever
  3. initialize LangGraph agent
  4. serve API + frontend
"""

import logging
import warnings
from contextlib import asynccontextmanager
from typing import AsyncIterator

import structlog
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from agent.graph import initialize_graph
from app.api.routes import router
from app.config import get_settings
from app.static_mount import mount_frontend
from retrieval.retriever import initialize_retriever

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="pandas")
warnings.filterwarnings("ignore", category=UserWarning, module="langchain")
warnings.filterwarnings("ignore", message=".*google.generativeai.*")
warnings.filterwarnings("ignore", message=".*allowed_objects.*")
warnings.filterwarnings("ignore", message=".*Convert_system_message_to_human.*")


def _configure_logging(log_level: str) -> None:
    """Configure structlog for structured output."""
    log_level_int = getattr(logging, log_level.upper(), logging.INFO)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer()
            if log_level.upper() == "DEBUG"
            else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level_int),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:  # noqa: ARG001
    """Initialize shared runtime dependencies once at startup."""
    settings = get_settings()
    _configure_logging(settings.log_level)

    logger = structlog.get_logger()
    logger.info("Starting SHL Recommender", env=settings.env, log_level=settings.log_level)

    retriever = initialize_retriever(settings)
    item_count = len(retriever._items)  # noqa: SLF001

    initialize_graph()

    logger.info(
        "Application startup complete",
        catalog_items=item_count,
        embedding_model=settings.embedding_model,
        agent_graph="compiled",
    )

    yield

    logger.info("Application shutting down")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    app = FastAPI(
        title="SHL Assessment Recommender",
        description=(
            "Conversational API that recommends SHL assessments based on role needs "
            "using LangGraph, Gemini, and hybrid retrieval."
        ),
        version="0.2.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Enable CORS for frontend integration (Vercel -> Render)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    app.include_router(router, prefix="/api/v1")
    mount_frontend(app)

    @app.get("/", include_in_schema=False)
    async def root_redirect():
        return RedirectResponse(url="/app")

    return app


app = create_app()


if __name__ == "__main__":
    _settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=_settings.env == "development",
        log_level=_settings.log_level.lower(),
    )
