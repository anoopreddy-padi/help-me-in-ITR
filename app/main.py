from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import get_advisor_service, router
from app.config import get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info(
        "Starting %s (%s / %s) with LLM_PROVIDER=%s",
        settings.app_name,
        settings.financial_year,
        settings.assessment_year,
        settings.llm_provider,
    )
    advisor = get_advisor_service()
    chunks_indexed = advisor.retriever.ingest_directory(settings.kb_data_dir)
    logger.info("Indexed %d tax rule chunks from %s", chunks_indexed, settings.kb_data_dir)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Hybrid RAG + Deterministic Indian Income Tax (FY 2025-26 / AY 2026-27) "
            "ITR Form & Regime Advisor."
        ),
        lifespan=lifespan,
    )

    cors_origins = settings.get_cors_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=cors_origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    return app


app = create_app()
