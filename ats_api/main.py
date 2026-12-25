"""Production FastAPI Entrypoint for ATSEval Resume Analysis API."""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .schemas import AnalyzeRequest, AnalyzeResponse, ErrorResponse, HealthResponse
from .services.ai_providers import get_ai_provider
from .services.analysis import API_VERSION, analyze
from .services.config_loader import (
    get_default_domain_taxonomy,
    get_default_locale_packs,
    get_default_scoring_config,
)
from .services.profile import get_role_classifier
from .services.rag import get_rag_retriever, rag_status
from .services.semantic_engine import get_semantic_engine
from .settings import get_settings

try:
    import spacy
except ImportError:
    spacy = None

settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("ats_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.getenv("SPACY_MODEL_PATH", str(Path(__file__).resolve().parents[1] / "ner_model"))
    app.state.nlp = None
    app.state.model_error = None
    if spacy is None:
        app.state.model_error = "spacy package not installed; using rule-based entity extraction fallback."
    else:
        try:
            app.state.nlp = spacy.load(model_path)
        except Exception as exc:
            app.state.model_error = f"Could not load spaCy model at {model_path}: {exc}"

    get_default_domain_taxonomy()
    get_default_scoring_config()
    get_default_locale_packs()
    get_role_classifier()
    get_rag_retriever()
    get_semantic_engine()
    get_ai_provider()
    app.state.ml_classifier_ready = True
    app.state.rag_ready = True
    logger.info("ats_api_startup_complete version=%s spacy_ready=%s", API_VERSION, app.state.nlp is not None)
    yield
    logger.info("ats_api_shutdown_complete")


app = FastAPI(
    title="ATSEval Engineering Resume Analysis API",
    version=API_VERSION,
    description=(
        "Stateless, evidence-grounded engineering resume evaluation API supporting `resume_only` and `job_description` modes. "
        "Scores are uncalibrated rubric estimates (0-100), not hiring probabilities. Raw resume and job-description text are never logged or persisted."
    ),
    openapi_tags=[
        {"name": "health", "description": "Service, model, taxonomy, and RAG readiness checks."},
        {"name": "analysis", "description": "Resume-only and job-description resume evaluation endpoints."},
    ],
    lifespan=lifespan,
)

if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

if settings.trusted_hosts:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.trusted_hosts)


@app.middleware("http")
async def request_id_and_timing_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    request.state.request_id = req_id
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("unhandled_error request_id=%s path=%s", req_id, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"request_id": req_id, "error_code": "internal_error", "detail": "Internal analysis error."},
            headers={"X-Request-ID": req_id},
        )
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    return response


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def root():
    return {
        "service": "ATSEval Engineering Resume Analysis API",
        "version": API_VERSION,
        "status": "running",
        "endpoints": {
            "health": "/health",
            "analyze": "/api/v1/ats/analyze",
            "docs": "/docs",
            "redoc": "/redoc",
            "openapi": "/openapi.json",
        },
    }


@app.api_route(
    "/health",
    methods=["GET", "HEAD"],
    response_model=HealthResponse,
    tags=["health"],
    summary="Check API, model, taxonomy, and retrieval readiness",
)
def health(request: Request):
    spacy_ready = request.app.state.nlp is not None
    ml_ready = getattr(request.app.state, "ml_classifier_ready", False)
    rag_info = rag_status()
    tax = get_default_domain_taxonomy()
    cfg = get_default_scoring_config()
    loc = get_default_locale_packs()
    status = "ok" if (spacy_ready and ml_ready) else "degraded"
    return {
        "status": status,
        "spacy_model_ready": spacy_ready,
        "spacy_model": os.getenv("SPACY_MODEL_PATH", "./ner_model"),
        "ml_classifier_ready": ml_ready,
        "rag_ready": bool(rag_info["local_rag_ready"]),
        "rag_kb_version": str(rag_info["kb_version"]),
        "versions": {
            "api_version": API_VERSION,
            "rubric_version": cfg.version,
            "taxonomy_version": tax.version,
            "locale_pack_version": str(loc.get("version", "1.0.0")),
            "rag_kb_version": str(rag_info["kb_version"]),
        },
        "llm_configured": bool(rag_info["llm_configured"]),
        "ai_provider": get_ai_provider().status(),
        "model_error": request.app.state.model_error,
    }


@app.post(
    "/api/v1/ats/analyze",
    response_model=AnalyzeResponse,
    tags=["analysis"],
    summary="Analyze resume text (resume-only or job-description mode)",
    responses={
        422: {"model": ErrorResponse, "description": "Request validation error."},
        504: {"model": ErrorResponse, "description": "Analysis exceeded configured request timeout."},
        500: {"model": ErrorResponse, "description": "Unexpected internal error."},
    },
)
async def analyze_resume(body: AnalyzeRequest, request: Request):
    req_id = getattr(request.state, "request_id", uuid.uuid4().hex)
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(
                analyze,
                resume_text=body.resume_text,
                job_description=body.job_description,
                nlp=request.app.state.nlp,
                top_n=body.top_n_recommendations,
                target_role=body.target_role,
                locale=body.locale,
                region=body.region,
                custom_weights=body.custom_weights,
            ),
            timeout=settings.request_timeout_seconds,
        )
    except asyncio.TimeoutError:
        logger.warning("ats_analyze_timeout request_id=%s timeout=%.1fs", req_id, settings.request_timeout_seconds)
        return JSONResponse(
            status_code=504,
            content={"request_id": req_id, "error_code": "analysis_timeout", "detail": "Analysis timed out."},
            headers={"X-Request-ID": req_id},
        )

    # Privacy-safe audit log: log only aggregate metrics, never raw resume_text or job_description
    logger.info(
        "ats_analyze_completed request_id=%s mode=%s overall_score=%s word_count=%s",
        req_id,
        result["mode"],
        result["overall_score"],
        result.get("ocr_hygiene", {}).get("word_count", 0),
    )
    return result
