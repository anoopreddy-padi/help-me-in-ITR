from functools import lru_cache
from pathlib import Path
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response

from app.config import get_settings
from app.schemas.itr_schemas import (
    AskTaxRulesRequest,
    AskTaxRulesResponse,
    DocumentExtractionResponse,
    HealthResponse,
    IngestResponse,
    ITRAnalysisResponse,
    TaxpayerProfile,
)
from app.services.advisor_service import AdvisorService

router = APIRouter()
FRONTEND_INDEX = Path(__file__).resolve().parent.parent.parent / "frontend" / "index.html"


FAVICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<rect width='64' height='64' rx='16' fill='#047857'/>"
    "<path d='M21 19h22M21 28h22M28 19c6 0 10 3.5 10 9s-4 9-10 9h-7l17 14' "
    "fill='none' stroke='#ffffff' stroke-width='5' stroke-linecap='round' stroke-linejoin='round'/>"
    "</svg>"
)


@router.get("/favicon.ico", include_in_schema=False)
async def serve_favicon() -> Response:
    return Response(
        content=FAVICON_SVG,
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse, include_in_schema=False)
async def serve_frontend() -> HTMLResponse:
    if FRONTEND_INDEX.exists():
        return HTMLResponse(content=FRONTEND_INDEX.read_text(encoding="utf-8"))
    return HTMLResponse(
        content="<h1>help-me-in-ITR API</h1><p>Open <a href='/docs'>/docs</a> for Swagger UI.</p>"
    )


@lru_cache
def get_advisor_service() -> AdvisorService:
    return AdvisorService(get_settings())


@router.api_route("/health", methods=["GET", "HEAD"], response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    settings = get_settings()
    advisor = get_advisor_service()
    groq_key = settings.resolve_groq_api_key()
    if groq_key and settings.llm_provider in ("groq", "fallback"):
        active_provider = f"groq:{settings.groq_model}"
    elif settings.llm_provider == "ollama":
        active_provider = f"ollama:{settings.ollama_model}"
    else:
        active_provider = "fallback"
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        llm_provider=active_provider,
        indexed_chunks=len(advisor.retriever.chunks),
        qdrant_collection=settings.qdrant_collection,
        embedding_model=settings.embedding_model,
        financial_year=settings.financial_year,
        assessment_year=settings.assessment_year,
    )


@router.post("/api/v1/ingest-kb", response_model=IngestResponse, tags=["Knowledge Base"])
async def ingest_knowledge_base() -> IngestResponse:
    settings = get_settings()
    advisor = get_advisor_service()
    chunks_indexed = advisor.retriever.ingest_directory(settings.kb_data_dir)
    return IngestResponse(
        status="indexed",
        chunks_indexed=chunks_indexed,
        collection=settings.qdrant_collection,
        qdrant_url=settings.qdrant_url,
    )


@router.post(
    "/api/v1/extract-documents",
    response_model=DocumentExtractionResponse,
    tags=["Documents"],
)
async def extract_documents(
    files: List[UploadFile] = File(..., description="Form 16 and/or AIS PDF files"),
    password: str = Form(default=""),
) -> DocumentExtractionResponse:
    if not files:
        raise HTTPException(status_code=400, detail="At least one PDF file is required.")

    payloads = []
    for upload in files:
        if not (upload.filename or "").lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type for '{upload.filename}'. Only PDF files are accepted.",
            )
        payloads.append((upload.filename or "upload.pdf", await upload.read()))

    advisor = get_advisor_service()
    return advisor.extract_documents(payloads, password=password)


@router.post(
    "/api/v1/analyze-itr",
    response_model=ITRAnalysisResponse,
    tags=["ITR Advisor"],
)
async def analyze_itr(profile: TaxpayerProfile) -> ITRAnalysisResponse:
    advisor = get_advisor_service()
    return await advisor.analyze_profile(profile)


@router.post(
    "/api/v1/analyze-itr-pdfs",
    response_model=ITRAnalysisResponse,
    tags=["ITR Advisor"],
)
async def analyze_itr_pdfs(
    files: List[UploadFile] = File(..., description="Form 16 and/or AIS PDF files"),
    password: str = Form(default=""),
) -> ITRAnalysisResponse:
    extraction = await extract_documents(files, password=password)
    advisor = get_advisor_service()
    result = await advisor.analyze_profile(extraction.extracted_profile)
    result.extracted_profile = extraction.extracted_profile
    result.extraction_warnings = extraction.warnings
    return result


@router.post(
    "/api/v1/ask-tax-rules",
    response_model=AskTaxRulesResponse,
    tags=["Knowledge Base"],
)
async def ask_tax_rules(request: AskTaxRulesRequest) -> AskTaxRulesResponse:
    advisor = get_advisor_service()
    return await advisor.ask_tax_rules(question=request.question, top_k=request.top_k)
