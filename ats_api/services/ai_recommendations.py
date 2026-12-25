"""AI-Powered Evidence-Grounded Recommendations, Bullet Rewriting, and RAG Synthesis."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .ai_extraction import StructuredResumeExtraction
from .ai_providers import AIProvider, get_ai_provider
from .config_loader import get_default_domain_taxonomy
from .rag import get_rag_retriever
from .scoring import QUANTIFIED_RE, _VERSION_OR_DATE_RE

_WEAK_START_RE = re.compile(
    r"^(?:responsible\s+for|worked\s+on|helped\s+(?:with|in)?|assisted\s+(?:in|with)?|tasked\s+with|involved\s+in|participated\s+in)\s+",
    re.I,
)


def _metric_hint_for_bullet(clean_lower: str) -> str:
    if any(k in clean_lower for k in ("ci/cd", "jenkins", "github actions", "pipeline", "deploy", "release", "build")):
        return "<e.g. X% faster release cycle or Y min/release saved if measured>"
    if any(k in clean_lower for k in ("test", "qa", "regression", "automation", "selenium", "cypress", "defect", "bug")):
        return "<e.g. X% test coverage or Y% fewer escaped defects if measured>"
    if any(k in clean_lower for k in ("api", "endpoint", "latency", "microservice", "backend", "server")):
        return "<e.g. X% latency reduction or Y req/sec throughput if measured>"
    if any(k in clean_lower for k in ("sql", "database", "query", "etl", "data", "warehouse")):
        return "<e.g. X% faster query runtime or Y records processed if measured>"
    if any(k in clean_lower for k in ("ui", "frontend", "react", "component", "page")):
        return "<e.g. X% faster page load or Y% Lighthouse/UX gain if measured>"
    return "<measurable outcome, e.g. latency/time/scale improvement if available>"


def _rewrite_bullet_internally(bullet: str, strong_verbs: List[str]) -> Dict[str, Any]:
    """Rewrite weak or unquantified bullets without inventing any metrics or technologies."""
    clean = re.sub(r"^[•▪●·\-*]\s+", "", bullet).strip()
    has_metric = bool(QUANTIFIED_RE.search(_VERSION_OR_DATE_RE.sub(" ", clean)))
    weak_match = _WEAK_START_RE.match(clean)

    rewritten = clean
    reason_parts: List[str] = []
    if weak_match:
        remainder = clean[weak_match.end():].strip()
        verb = "Engineered" if any(k in remainder.lower() for k in ("api", "service", "system", "pipeline", "model", "app")) else "Delivered"
        if strong_verbs and verb.lower() not in {v.lower() for v in strong_verbs}:
            verb = strong_verbs[0].capitalize()
        rewritten = f"{verb} {remainder[0].lower() + remainder[1:] if len(remainder) > 1 else remainder}".rstrip(".")
        reason_parts.append("Replaced passive phrasing with an ownership action verb")
    elif not any(clean.lower().startswith(v.lower()) for v in strong_verbs):
        rewritten = f"Developed and {clean[0].lower() + clean[1:] if len(clean) > 1 else clean}".rstrip(".")
        reason_parts.append("Strengthened opening with a direct action verb")

    if not has_metric:
        hint = _metric_hint_for_bullet(clean.lower())
        rewritten = f"{rewritten.rstrip('.')} — achieving {hint}."
        reason_parts.append("Added context-aware truthful-metric placeholder (supply only if measured)")
    elif not rewritten.endswith("."):
        rewritten += "."

    return {
        "original_bullet": clean,
        "improved_rewrite": rewritten,
        "rationale": "; ".join(reason_parts) or "Refined action framing while preserving original facts.",
        "fabricated_facts": False,
    }


def generate_ai_intelligence_insights(
    extraction: StructuredResumeExtraction,
    likely_role: Optional[str],
    estimated_years: Optional[float],
    job_alignment: Optional[Dict[str, Any]],
    consistency_data: Dict[str, Any],
    impact_analysis: Dict[str, Any],
    ai_provider: Optional[AIProvider] = None,
) -> Dict[str, Any]:
    """Produce personalized bullet rewrites, RAG-synthesized guidance, and interview prep."""
    provider = ai_provider or get_ai_provider()
    tax = get_default_domain_taxonomy()
    rag = get_rag_retriever()
    strong_verbs = list(tax.action_verbs.get("strong", ["engineered", "built", "delivered", "optimized"]))

    # Collect candidate bullets from verified work_experience and projects
    candidate_bullets: List[str] = []
    for w in extraction.work_experience:
        candidate_bullets.extend(w.bullets)
    for p in extraction.projects:
        candidate_bullets.extend(p.bullets)

    weak_or_unquantified = [
        b for b in candidate_bullets
        if _WEAK_START_RE.match(b.strip()) or not QUANTIFIED_RE.search(_VERSION_OR_DATE_RE.sub(" ", b))
    ][:5]

    bullet_rewrites: List[Dict[str, Any]] = []
    rewrite_meta: Dict[str, Any] = {"provider": provider.provider_name, "used_external_llm": False}
    if weak_or_unquantified:
        if provider.provider_name != "internal_semantic_engine":
            ext_rewrites, rewrite_meta = provider.rewrite_bullets(weak_or_unquantified, role_context=likely_role)
            if ext_rewrites:
                bullet_rewrites = ext_rewrites
        if not bullet_rewrites:
            bullet_rewrites = [_rewrite_bullet_internally(b, strong_verbs) for b in weak_or_unquantified]

    # Career stage & RAG retrieval
    career_stage = "early-career / fresher" if (estimated_years or 0.0) < 1.0 else (
        "mid-level" if (estimated_years or 0.0) < 5.0 else "senior"
    )
    query_parts = [likely_role or "software engineering", career_stage]
    if job_alignment and job_alignment.get("missing_requirements"):
        query_parts.extend(m["keyword"] for m in job_alignment["missing_requirements"][:3])
    rag_docs = rag.retrieve(" ".join(query_parts), role=likely_role, top_k=3)
    if not rag_docs:
        rag_docs = rag.retrieve(" ".join(query_parts), role=None, top_k=3)

    rag_summary: Optional[str] = None
    if provider.provider_name != "internal_semantic_engine" and rag_docs:
        rag_summary, _ = provider.synthesize_rag(
            " ".join(query_parts),
            rag_docs,
            {"career_stage": career_stage, "likely_role": likely_role},
        )
    if not rag_summary:
        role_lbl = likely_role or "engineering"
        if rag_docs:
            doc_snippets = " ".join(str(d.get("text", "")) for d in rag_docs[:2]).strip()
            rag_summary = f"[{career_stage} | {role_lbl}] {doc_snippets}"
        else:
            rag_summary = f"[{career_stage} | {role_lbl}] Focus on pairing listed skills with concrete project or work outcomes."

    uncorroborated = list(consistency_data.get("uncorroborated_skills", []))[:5]
    missing_jd = [m["keyword"] for m in (job_alignment or {}).get("missing_requirements", [])[:5]]
    demonstrated = [c.value for c in extraction.skills_demonstrated[:6]]

    personalized_recs: List[Dict[str, Any]] = []
    if provider.provider_name != "internal_semantic_engine":
        ext_recs, _ = provider.generate_recommendations(
            {
                "likely_role": likely_role,
                "career_stage": career_stage,
                "demonstrated_skills": demonstrated,
                "uncorroborated_skills": uncorroborated,
                "missing_jd_requirements": missing_jd,
                "rag_guidance": rag_docs[:2],
            }
        )
        if ext_recs:
            personalized_recs = ext_recs[:5]

    if not personalized_recs:
        if uncorroborated:
            personalized_recs.append({
                "area": "Skill Evidence",
                "recommendation": f"Add project or experience context showing how you applied: {', '.join(uncorroborated[:4])}.",
            })
        if missing_jd:
            personalized_recs.append({
                "area": "Target JD Alignment",
                "recommendation": f"Address missing JD requirements ({', '.join(missing_jd[:4])}) only where you have real experience.",
            })
        if bullet_rewrites:
            personalized_recs.append({
                "area": "Impact Framing",
                "recommendation": f"Upgrade {len(bullet_rewrites)} unquantified or passive bullet(s) using ownership verbs and measurable outcomes.",
            })

    interview_prep: List[str] = []
    if demonstrated:
        interview_prep.append(
            f"Prepare architecture and trade-off walkthroughs for your verified skills: {', '.join(demonstrated[:4])}."
        )
    if uncorroborated:
        interview_prep.append(
            f"Review practical fundamentals for skills listed without project bullets ({', '.join(uncorroborated[:3])}) or remove them if unused."
        )
    if missing_jd:
        interview_prep.append(
            f"For the target JD, be ready to discuss adjacent experience or learning plans for: {', '.join(missing_jd[:3])}."
        )

    return {
        "career_stage": career_stage,
        "provider": provider.provider_name,
        "used_external_llm": bool(rewrite_meta.get("used_external_llm", False)),
        "personalized_recommendations": personalized_recs,
        "bullet_rewrites": bullet_rewrites,
        "rag_guidance_summary": rag_summary,
        "rag_sources": [f"{d['source_id']} - {d['title']}" for d in rag_docs],
        "interview_preparation": interview_prep,
    }
