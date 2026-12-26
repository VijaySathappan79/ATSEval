"""Pydantic Schemas for 7-Axis Evidence-Grounded Resume Evaluation API."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "resume_text": "Jane Doe\njane@example.com | +1-555-123-4567\nSUMMARY\nBackend Engineer interested in distributed systems.\nEXPERIENCE\nBackend Engineer, Acme (Jan 2022 - Present)\n- Built FastAPI microservices in Python and PostgreSQL, reducing latency by 35%.\nSKILLS\nPython, FastAPI, PostgreSQL, Docker\nEDUCATION\nB.Tech in Computer Science (2017 - 2021)",
                    "target_role": "Backend Software Engineer",
                    "locale": "en",
                    "region": "US",
                    "top_n_recommendations": 10,
                }
            ]
        },
    )
    resume_text: str = Field(..., min_length=1, max_length=200_000, description="Plain or OCR-extracted resume text.")
    job_description: Optional[str] = Field(None, max_length=100_000, description="Optional job description for job_description mode.")
    target_role: Optional[str] = Field(None, max_length=200, description="Optional user-supplied target role (preserved verbatim if unmapped).")
    locale: Optional[str] = Field(None, max_length=32, description="Optional BCP-47/ISO language code (e.g. 'en', 'de', 'fr', 'es').")
    region: Optional[str] = Field(None, max_length=32, description="Optional region/country code (e.g. 'US', 'IN', 'DE').")
    custom_weights: Optional[Dict[str, float]] = Field(None, description="Optional keyword weight overrides in job_description mode.")
    top_n_recommendations: int = Field(10, ge=0, le=50, description="Maximum number of prioritized suggestions returned.")


class DimensionLedger(BaseModel):
    dimension_name: str
    score: Optional[float] = Field(None, ge=0.0, le=100.0)
    weight: float = Field(..., ge=0.0, le=1.0)
    weighted_points: float = Field(..., ge=0.0, le=100.0)
    evidence_used: List[str] = Field(default_factory=list)
    rule_or_criterion: str = ""
    deductions_or_bonuses: List[str] = Field(default_factory=list)
    confidence_or_status: str = "evaluated"


class InferredProfile(BaseModel):
    supplied_target_role: Optional[str] = None
    likely_role: Optional[str] = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    top_roles: List[Dict[str, Any]] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)
    abstention_reason: Optional[str] = None
    estimated_years_experience: Optional[float] = None
    experience_derivation: str


class WeightedKeyword(BaseModel):
    keyword: str
    category: str
    weight: float = Field(..., ge=0.0)
    frequency: int = Field(..., ge=1)
    sections_found: List[str] = Field(default_factory=list)
    extraction_source: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    score_contribution: float = Field(..., ge=0.0)
    stuffing_flag: bool = False


class Suggestion(BaseModel):
    priority: Literal["high", "medium", "low"]
    category: str
    estimated_gain: float = Field(..., ge=0.0)
    target_section: str
    evidence_and_root_cause: str
    next_step: str
    example_rewrite: Optional[str] = None
    rag_sources: List[str] = Field(default_factory=list)


class AnalyzeResponse(BaseModel):
    mode: Literal["resume_only", "job_description", "rejected"]
    locale_status: Dict[str, Any] = Field(default_factory=dict)
    resume_detection: Dict[str, Any]
    overall_score: Optional[float] = Field(None, ge=0.0, le=100.0)
    projected_score: Optional[float] = Field(None, ge=0.0, le=100.0)
    projected_score_assumptions: List[str] = Field(default_factory=list)
    projected_score_breakdown: Dict[str, Any] = Field(default_factory=dict)
    score_ledger: Dict[str, DimensionLedger] = Field(default_factory=dict)
    inferred_profile: Optional[InferredProfile] = None
    recommended_roles: List[Dict[str, Any]] = Field(default_factory=list)
    extracted_entities: Dict[str, List[str]] = Field(default_factory=dict)
    weighted_keywords: List[WeightedKeyword] = Field(default_factory=list)
    job_alignment: Optional[Dict[str, Any]] = None
    evidence_consistency: Dict[str, Any] = Field(default_factory=dict)
    education_analysis: Dict[str, Any] = Field(default_factory=dict)
    structure_audit: Dict[str, Any] = Field(default_factory=dict)
    impact_analysis: Dict[str, Any] = Field(default_factory=dict)
    ocr_hygiene: Dict[str, Any] = Field(default_factory=dict)
    contact_findings: Dict[str, Any] = Field(default_factory=dict)
    strengths: List[str] = Field(default_factory=list)
    gaps: List[str] = Field(default_factory=list)
    parsing_issues: List[str] = Field(default_factory=list)
    inconsistencies: List[str] = Field(default_factory=list)
    suggestions: List[Suggestion] = Field(default_factory=list)
    ai_intelligence: Dict[str, Any] = Field(default_factory=dict)
    versions: Dict[str, str] = Field(default_factory=dict)
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    disclaimer: str = ""


class HealthResponse(BaseModel):
    status: str
    spacy_model_ready: bool
    spacy_model: str
    ml_classifier_ready: bool
    rag_ready: bool
    rag_kb_version: str
    versions: Dict[str, str] = Field(default_factory=dict)
    llm_configured: bool
    ai_provider: Dict[str, Any] = Field(default_factory=dict)
    model_error: Optional[str] = None


class ErrorResponse(BaseModel):
    request_id: str
    error_code: str
    detail: str
