"""LLM-Ready Structured Resume Extraction & Deterministic Evidence Verification."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from .ai_providers import AIProvider, get_ai_provider
from .relevance import _parse_work_units

VerificationStatus = Literal["verified_in_text", "inferred_from_stack", "unverified"]


class ExtractedClaim(BaseModel):
    value: str
    supporting_text: str
    source_section: str = "unknown"
    confidence: float = Field(0.85, ge=0.0, le=1.0)
    verification_status: VerificationStatus = "verified_in_text"


class WorkEntryClaim(BaseModel):
    title: str
    bullets: List[str] = Field(default_factory=list)
    supporting_text: str
    source_section: str = "experience"
    confidence: float = Field(0.9, ge=0.0, le=1.0)
    verification_status: VerificationStatus = "verified_in_text"


class ProjectEntryClaim(BaseModel):
    title: str
    bullets: List[str] = Field(default_factory=list)
    supporting_text: str
    source_section: str = "projects"
    confidence: float = Field(0.9, ge=0.0, le=1.0)
    verification_status: VerificationStatus = "verified_in_text"


class StructuredResumeExtraction(BaseModel):
    skills_listed: List[ExtractedClaim] = Field(default_factory=list)
    skills_demonstrated: List[ExtractedClaim] = Field(default_factory=list)
    work_experience: List[WorkEntryClaim] = Field(default_factory=list)
    projects: List[ProjectEntryClaim] = Field(default_factory=list)
    quantified_outcomes: List[ExtractedClaim] = Field(default_factory=list)
    education: List[ExtractedClaim] = Field(default_factory=list)
    certifications: List[ExtractedClaim] = Field(default_factory=list)
    interests: List[ExtractedClaim] = Field(default_factory=list)
    extraction_provider: str = "internal_semantic_engine"
    fallback_used: bool = False


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _is_grounded_in_text(snippet: str, normalized_resume: str) -> bool:
    if not snippet or not snippet.strip():
        return False
    norm_snip = _norm_ws(snippet)
    if len(norm_snip) >= 3 and norm_snip in normalized_resume:
        return True
    # Check key tokens for slightly reformatted spans
    tokens = [t for t in re.findall(r"[a-z0-9+#.]{2,}", norm_snip) if len(t) >= 3]
    if not tokens:
        return False
    hits = sum(1 for tok in tokens if tok in normalized_resume)
    return (hits / len(tokens)) >= 0.75


def verify_extraction_against_text(
    extraction: StructuredResumeExtraction,
    resume_text: str,
) -> StructuredResumeExtraction:
    """Deterministically verify every extracted claim against original resume_text."""
    norm_resume = _norm_ws(resume_text)

    def _verify_claims(claims: List[ExtractedClaim]) -> List[ExtractedClaim]:
        verified: List[ExtractedClaim] = []
        for c in claims:
            if c.verification_status == "inferred_from_stack" and _is_grounded_in_text(c.supporting_text, norm_resume):
                verified.append(c)
            elif _is_grounded_in_text(c.supporting_text, norm_resume):
                verified.append(c.model_copy(update={"verification_status": "verified_in_text"}))
            else:
                verified.append(c.model_copy(update={"verification_status": "unverified", "confidence": min(c.confidence, 0.25)}))
        return verified

    verified_work = [
        w.model_copy(
            update={
                "verification_status": "verified_in_text" if _is_grounded_in_text(w.supporting_text, norm_resume) else "unverified"
            }
        )
        for w in extraction.work_experience
    ]
    verified_proj = [
        p.model_copy(
            update={
                "verification_status": "verified_in_text" if _is_grounded_in_text(p.supporting_text, norm_resume) else "unverified"
            }
        )
        for p in extraction.projects
    ]

    return extraction.model_copy(
        update={
            "skills_listed": _verify_claims(extraction.skills_listed),
            "skills_demonstrated": _verify_claims(extraction.skills_demonstrated),
            "work_experience": verified_work,
            "projects": verified_proj,
            "quantified_outcomes": _verify_claims(extraction.quantified_outcomes),
            "education": _verify_claims(extraction.education),
            "certifications": _verify_claims(extraction.certifications),
            "interests": _verify_claims(extraction.interests),
        }
    )


def _find_supporting_span(term: str, section_texts: Dict[str, str], fallback_text: str) -> Tuple[str, str]:
    for sec in ("experience", "projects", "skills", "summary", "education", "certifications"):
        txt = section_texts.get(sec, "")
        if not txt:
            continue
        m = re.search(rf"[^.!?\n]*\b{re.escape(term)}\b[^.!?\n]*", txt, re.I)
        if m:
            return m.group(0).strip()[:180], sec
    m2 = re.search(rf"[^.!?\n]*\b{re.escape(term)}\b[^.!?\n]*", fallback_text, re.I)
    return (m2.group(0).strip()[:180] if m2 else term), "resume"


def extract_structured_resume(
    resume_text: str,
    flat_text: str,
    section_texts: Dict[str, str],
    weighted_keywords: List[Dict[str, Any]],
    relevance_data: Dict[str, Any],
    education_analysis: Dict[str, Any],
    impact_analysis: Dict[str, Any],
    extracted_entities: Dict[str, List[str]],
    line_preserved_sections: Optional[Dict[str, str]] = None,
    ai_provider: Optional[AIProvider] = None,
) -> Tuple[StructuredResumeExtraction, Dict[str, Any]]:
    """Run LLM structured extraction when an external/Ollama provider is active, else build verified internal extraction."""
    provider = ai_provider or get_ai_provider()
    provider_meta: Dict[str, Any] = {"provider": provider.provider_name, "used_external_llm": False, "fallback_used": False}

    if provider.provider_name != "internal_semantic_engine":
        llm_res, meta = provider.extract_structured(resume_text, StructuredResumeExtraction)
        provider_meta = meta
        if isinstance(llm_res, StructuredResumeExtraction):
            verified = verify_extraction_against_text(
                llm_res.model_copy(update={"extraction_provider": provider.provider_name, "fallback_used": False}),
                resume_text,
            )
            return verified, provider_meta

    # Internal zero-key evidence-grounded extraction
    demonstrated_set = set(relevance_data.get("demonstrated_skills", []))
    skills_listed: List[ExtractedClaim] = []
    skills_demonstrated: List[ExtractedClaim] = []

    for kw in weighted_keywords:
        name = str(kw["keyword"])
        span, sec = _find_supporting_span(name, section_texts, flat_text)
        claim = ExtractedClaim(
            value=name,
            supporting_text=span,
            source_section=sec,
            confidence=float(kw.get("confidence", 0.85)),
            verification_status="verified_in_text",
        )
        if "skills" in kw.get("sections_found", []):
            skills_listed.append(claim)
        if name in demonstrated_set or "experience" in kw.get("sections_found", []) or "projects" in kw.get("sections_found", []):
            skills_demonstrated.append(claim)

    lp_secs = line_preserved_sections or section_texts
    work_units = _parse_work_units(lp_secs.get("experience", ""), "experience")
    proj_units = _parse_work_units(lp_secs.get("projects", ""), "projects")

    work_claims: List[WorkEntryClaim] = []
    for u in work_units:
        bullets = list(u.get("bullets", []))
        supp = f"{u.get('title', '')} {' '.join(bullets[:2])}".strip()[:220]
        work_claims.append(WorkEntryClaim(title=str(u.get("title", "")), bullets=bullets, supporting_text=supp))

    proj_claims: List[ProjectEntryClaim] = []
    for u in proj_units:
        bullets = list(u.get("bullets", []))
        supp = f"{u.get('title', '')} {' '.join(bullets[:2])}".strip()[:220]
        proj_claims.append(ProjectEntryClaim(title=str(u.get("title", "")), bullets=bullets, supporting_text=supp))

    quant_claims = [
        ExtractedClaim(
            value=ex,
            supporting_text=ex,
            source_section="experience/projects",
            confidence=0.92,
            verification_status="verified_in_text",
        )
        for ex in impact_analysis.get("quantified_examples", [])
    ]

    edu_claims = [
        ExtractedClaim(
            value=f"{e.get('degree') or 'Education'} ({e.get('raw_grade') or e.get('dates') or 'listed'})",
            supporting_text=str(e.get("raw_line") or e.get("degree") or "education")[:180],
            source_section="education",
            confidence=0.9,
            verification_status="verified_in_text",
        )
        for e in education_analysis.get("entries", [])
    ]

    cert_claims = [
        ExtractedClaim(
            value=c,
            supporting_text=_find_supporting_span(c, section_texts, flat_text)[0],
            source_section="certifications",
            confidence=0.9,
            verification_status="verified_in_text",
        )
        for c in extracted_entities.get("CERTIFICATION", [])
    ]

    interest_claims = [
        ExtractedClaim(
            value=str(it.get("interest", "")),
            supporting_text=str(it.get("interest", "")),
            source_section=str(it.get("source_section", "summary")),
            confidence=float(it.get("confidence", 0.75)),
            verification_status="verified_in_text",
        )
        for it in relevance_data.get("interest_details", [])
    ]

    extraction = StructuredResumeExtraction(
        skills_listed=skills_listed,
        skills_demonstrated=skills_demonstrated,
        work_experience=work_claims,
        projects=proj_claims,
        quantified_outcomes=quant_claims,
        education=edu_claims,
        certifications=cert_claims,
        interests=interest_claims,
        extraction_provider=provider.provider_name,
        fallback_used=bool(provider_meta.get("fallback_used", False)),
    )
    return verify_extraction_against_text(extraction, resume_text), provider_meta
