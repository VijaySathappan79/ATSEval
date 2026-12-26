"""Stateless Resume Evaluation Orchestrator (resume_only and job_description modes)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from .ai_extraction import extract_structured_resume
from .ai_providers import get_ai_provider
from .ai_recommendations import generate_ai_intelligence_insights
from .config_loader import (
    DomainTaxonomy,
    RAGKnowledgeBase,
    ScoringConfig,
    get_default_domain_taxonomy,
    get_default_education_scales_config,
    get_default_locale_packs,
    get_default_rag_kb,
    get_default_scoring_config,
    get_default_structure_rating_config,
)
from .education import analyze_education
from .entities import extract_entities
from .locale import detect_locale, merge_multilingual_vocabularies
from .profile import analyze_experience_timeline, get_role_classifier
from .providers import (
    EntityExtractorProvider,
    KnowledgeRetrieverProvider,
    RoleClassifierProvider,
)
from .rag import CuratedRAGRetriever, get_rag_retriever
from .recommendations import build_recommendations
from .relevance import compute_relevance
from .resume_detector import detect_resume
from .scoring import (
    QUANTIFIED_RE,
    analyze_writing_impact,
    compute_seven_axis_ledger,
    compute_structure_rating,
    compute_weighted_keywords,
    evaluate_evidence_consistency,
    evaluate_job_description,
    segment_sections,
)
from .semantic_engine import get_semantic_engine
from .text_cleaner import clean_ocr_text

API_VERSION = "3.0.0"


def analyze(
    resume_text: str,
    job_description: Optional[str] = None,
    nlp=None,
    top_n: int = 10,
    target_role: Optional[str] = None,
    locale: Optional[str] = None,
    region: Optional[str] = None,
    custom_weights: Optional[Dict[str, float]] = None,
    taxonomy: Optional[DomainTaxonomy] = None,
    scoring_config: Optional[ScoringConfig] = None,
    rag_kb: Optional[RAGKnowledgeBase] = None,
    role_classifier: Optional[RoleClassifierProvider] = None,
    rag_retriever: Optional[KnowledgeRetrieverProvider] = None,
    extra_extractors: Optional[List[EntityExtractorProvider]] = None,
    actual_page_count: Optional[int] = None,
    structure_rating_config: Optional[Dict[str, object]] = None,
    locale_packs: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Run locale resolution, resume detection, and 7-axis evaluation."""
    tax = taxonomy or get_default_domain_taxonomy()
    cfg = scoring_config or get_default_scoring_config()
    kb = rag_kb or get_default_rag_kb()
    sr_cfg = structure_rating_config or get_default_structure_rating_config()
    loc_packs = locale_packs or get_default_locale_packs()

    classifier = role_classifier or get_role_classifier()
    retriever = rag_retriever or (CuratedRAGRetriever(kb) if rag_kb is not None else get_rag_retriever())
    mode = "job_description" if (job_description and job_description.strip()) else "resume_only"

    locale_status = detect_locale(resume_text, supplied_locale=locale, supplied_region=region, locale_packs=loc_packs)
    merged_sec_vocab, merged_months = merge_multilingual_vocabularies(tax, locale_packs=loc_packs)

    flat_text, stats = clean_ocr_text(resume_text)
    line_preserved = str(stats["line_preserved_text"])
    ocr_issues = list(stats["issues"])
    word_count = int(stats["word_count"])

    # 1. Section segmentation & Entity Extraction (multilingual headers)
    section_texts, detected_sections, missing_sections, section_stats, section_order, explicit_headers, line_preserved_sections = segment_sections(
        line_preserved, flat_text, taxonomy=tax, section_vocab_override=merged_sec_vocab
    )

    spacy_skills: List[str] = []
    if nlp is not None:
        try:
            spacy_skills = [e.text.strip() for e in nlp(flat_text[:10000]).ents if e.label_ in {"SKILL", "SKILLS"}]
        except Exception:
            spacy_skills = []

    extracted_entities, contact = extract_entities(
        flat_text,
        resume_text,
        nlp=nlp,
        taxonomy=tax,
        extra_extractors=extra_extractors,
    )

    # 2. Resume Detection Gate (runs BEFORE any scoring)
    detection = detect_resume(
        raw_text=resume_text,
        flat_text=flat_text,
        detected_sections=detected_sections,
        extracted_entities=extracted_entities,
        taxonomy=tax,
        structure_cfg=sr_cfg,
    )
    if not detection["is_resume"]:
        return {
            "mode": "rejected",
            "locale_status": locale_status,
            "resume_detection": detection,
            "overall_score": None,
            "projected_score": None,
            "projected_score_assumptions": [],
            "score_ledger": {},
            "inferred_profile": None,
            "extracted_entities": {},
            "weighted_keywords": [],
            "job_alignment": None,
            "evidence_consistency": {},
            "education_analysis": {},
            "structure_audit": {},
            "impact_analysis": {},
            "ocr_hygiene": {
                "raw_word_count": int(stats["raw_word_count"]),
                "word_count": word_count,
                "estimated_pages": actual_page_count if actual_page_count is not None else int(stats["estimated_pages"]),
                "page_count_label": "actual" if actual_page_count is not None else "estimated",
                "issues": ocr_issues,
                "cleanup_applied": stats["cleanup_applied"],
            },
            "contact_findings": {},
            "strengths": [],
            "gaps": [],
            "parsing_issues": ocr_issues,
            "inconsistencies": [],
            "suggestions": [],
            "versions": {
                "api_version": API_VERSION,
                "rubric_version": cfg.version,
                "taxonomy_version": tax.version,
                "locale_pack_version": str(loc_packs.get("version", "1.0.0")),
                "model_version": getattr(classifier, "model_version", "1.0.0"),
                "rag_kb_version": retriever.kb_version,
            },
            "sources": [locale_status.get("provenance", {})] if locale_status.get("provenance") else [],
            "limitations": [l for l in [locale_status.get("limitation")] if l],
            "disclaimer": "Input rejected by resume detection before scoring.",
        }

    # 3. Profile & Experience Inference
    if hasattr(classifier, "infer_role_with_candidates"):
        likely_role, role_conf, top_roles = classifier.infer_role_with_candidates(
            flat_text, extracted_entities, target_role=target_role
        )
    else:
        likely_role, role_conf = classifier.infer_role(flat_text, extracted_entities, target_role=target_role)
        top_roles = [{"role": likely_role, "confidence": role_conf}] if likely_role else []
    role_evidence = []
    abstention_reason = None
    if likely_role:
        role_evidence = [f"Matched skills={len(extracted_entities.get('SKILL', []))}, designations={len(extracted_entities.get('DESIGNATION', []))}"]
    else:
        abstention_reason = "Insufficient role-specific skills or title signals to infer a reliable role."

    timeline_checks = analyze_experience_timeline(
        section_texts.get("experience", ""),
        resume_text,
        education_text=section_texts.get("education", ""),
        extra_months=merged_months,
    )
    education_analysis = analyze_education(
        line_preserved_sections.get("education", ""),
        edu_cfg=get_default_education_scales_config(),
    )

    # 4. Weighted Keywords, Impact, Consistency & Optional JD Alignment
    weighted_keywords, skill_depth_score, stuffed_keywords = compute_weighted_keywords(
        flat_text,
        section_texts,
        likely_role,
        taxonomy=tax,
        scoring_cfg=cfg,
        rag_kb=kb,
        spacy_skills=spacy_skills,
    )
    # Check bullet length and metrics ONLY in Experience and Projects (not Summary/Education/Skills)
    exp_proj_text = "\n".join(
        part for part in (line_preserved_sections.get("experience", ""), line_preserved_sections.get("projects", ""))
        if part.strip()
    )
    impact_analysis, bullet_diagnostics = analyze_writing_impact(
        exp_proj_text,
        exp_proj_text,
        taxonomy=tax,
        scoring_cfg=cfg,
    )
    structure_rating_res = compute_structure_rating(
        detected_sections=detected_sections,
        explicit_headers=explicit_headers,
        section_texts=section_texts,
        section_stats=section_stats,
        contact=contact,
        word_count=word_count,
        bullet_diagnostics=bullet_diagnostics,
        structure_rating_cfg=sr_cfg,
    )
    consistency_data, consistency_score = evaluate_evidence_consistency(
        weighted_keywords, timeline_checks, section_texts
    )
    relevance_data = compute_relevance(
        line_preserved_text=line_preserved,
        section_texts=section_texts,
        weighted_keywords=weighted_keywords,
        section_vocab=tax.section_vocabularies,
        quantified_re=QUANTIFIED_RE,
        line_preserved_sections=line_preserved_sections,
    )
    # Extend evidence_consistency with AI semantic coherence + relevance without employer-prestige bias
    sem_engine = get_semantic_engine()
    role_neutral_text = " ".join(
        [
            " ".join(str(k["keyword"]) for k in weighted_keywords),
            section_texts.get("summary", ""),
            section_texts.get("projects", ""),
        ]
    ).strip() or flat_text
    sem_role_matches = sem_engine.match_role_competencies(role_neutral_text, top_k=3)
    ai_coherence_pct = min(100.0, round(float(sem_role_matches[0]["semantic_score"]) * 115.0, 2)) if sem_role_matches else 50.0
    combined_consistency = round(
        0.35 * consistency_score
        + 0.45 * float(relevance_data["evidence_consistency_score"])
        + 0.20 * ai_coherence_pct,
        2,
    )
    consistency_data["ai_semantic_coherence"] = ai_coherence_pct
    consistency_data["relevance_score_out_of_10"] = relevance_data["relevance_score_out_of_10"]
    consistency_data["relevance_analysis"] = relevance_data
    consistency_score = combined_consistency

    job_alignment = None
    jd_score = None
    if mode == "job_description":
        job_alignment, jd_score = evaluate_job_description(
            flat_text, str(job_description), taxonomy=tax, custom_weights=custom_weights
        )

    # Flag out-of-place date ranges (e.g. inside Skills or Summary) without guessing where they belong
    out_of_place_date_flags: List[str] = []
    out_of_place_date_re = re.compile(r"\b(?:19|20)\d{2}\s*(?:-|–|—|to)\s*(?:(?:19|20)\d{2}|Present|Current)\b", re.I)
    for sec_check in ("skills", "summary"):
        if out_of_place_date_re.search(section_texts.get(sec_check, "")):
            flag_msg = f"Out-of-place date range detected in '{sec_check}' section."
            out_of_place_date_flags.append(flag_msg)
            ocr_issues.append(flag_msg)

    # 5. 7-Axis Decimal Ledger & Reconciled Overall Score
    score_ledger, overall_score = compute_seven_axis_ledger(
        mode=mode,
        scoring_cfg=cfg,
        skill_depth_score=skill_depth_score,
        weighted_keywords=weighted_keywords,
        stuffed_keywords=stuffed_keywords,
        impact_analysis=impact_analysis,
        bullet_diagnostics=bullet_diagnostics,
        consistency_data=consistency_data,
        consistency_score=consistency_score,
        detected_sections=detected_sections,
        section_stats=section_stats,
        structure_score_override=float(structure_rating_res["structure_score"]),
        structure_rating_label=str(structure_rating_res["structure_rating"]),
        structure_rule_breakdown=list(structure_rating_res["rule_breakdown"]),
        timeline_checks=timeline_checks,
        ocr_issues=ocr_issues,
        word_count=word_count,
        contact=contact,
        likely_role=likely_role,
        role_confidence=role_conf,
        job_alignment_score=jd_score,
    )

    # 6. Grounded Findings & Projected Score
    strengths, gaps, parsing_issues, inconsistencies, suggestions, projected_score, proj_assumptions = build_recommendations(
        mode=mode,
        flat_text=flat_text,
        likely_role=likely_role,
        ledger=score_ledger,
        overall_score=overall_score,
        detected_sections=detected_sections,
        missing_sections=missing_sections,
        contact=contact,
        timeline_checks=timeline_checks,
        weighted_keywords=weighted_keywords,
        stuffed_keywords=stuffed_keywords,
        impact_analysis=impact_analysis,
        bullet_diagnostics=bullet_diagnostics,
        consistency_data=consistency_data,
        ocr_issues=ocr_issues,
        word_count=word_count,
        job_alignment=job_alignment,
        top_n=top_n,
        scoring_cfg=cfg,
        rag_retriever=retriever,
    )

    # 7. AI-Native Structured Extraction, Semantic Intelligence & Personalized Guidance
    ai_provider = get_ai_provider()
    structured_extraction, extraction_meta = extract_structured_resume(
        resume_text=resume_text,
        flat_text=flat_text,
        section_texts=section_texts,
        weighted_keywords=weighted_keywords,
        relevance_data=relevance_data,
        education_analysis=education_analysis,
        impact_analysis=impact_analysis,
        extracted_entities=extracted_entities,
        line_preserved_sections=line_preserved_sections,
        ai_provider=ai_provider,
    )
    jd_sem_alignment = (
        sem_engine.score_jd_semantic_alignment(
            flat_text,
            str(job_description),
            experience_text=section_texts.get("experience", ""),
            projects_text=section_texts.get("projects", ""),
        )
        if mode == "job_description"
        else None
    )
    missing_kw_targets = [m["keyword"] for m in (job_alignment or {}).get("missing_requirements", [])]
    sem_equivalences = (
        sem_engine.detect_semantic_skill_equivalences(flat_text, missing_kw_targets)
        if missing_kw_targets
        else []
    )

    # Build actionable "Recommended Roles to Apply" using semantic matches + RAG role benchmarks
    resume_kw_lower = {str(k["keyword"]).casefold() for k in weighted_keywords}
    recommended_roles: List[Dict[str, Any]] = []
    for rm in sem_role_matches:
        r_name = str(rm["role"])
        sem_pct = round(min(99.0, max(15.0, float(rm["semantic_score"]) * 115.0)), 1)
        bench = kb.role_benchmarks.get(r_name, {})
        core = list(bench.get("core_skills", []))
        matched_core = [s for s in core if s.casefold() in resume_kw_lower]
        missing_core = [s for s in core if s.casefold() not in resume_kw_lower][:5]
        fit_label = "Strong Fit" if sem_pct >= 70.0 else ("Moderate Fit" if sem_pct >= 45.0 else "Partial Fit")
        recommended_roles.append({
            "role": r_name,
            "fit_score": sem_pct,
            "fit_label": fit_label,
            "matched_core_skills": matched_core,
            "missing_core_skills": missing_core,
        })
    if mode == "resume_only" and recommended_roles and "role_alignment" in score_ledger:
        top_str = ", ".join(f"{r['role']} ({r['fit_score']}%)" for r in recommended_roles[:3])
        score_ledger["role_alignment"]["evidence_used"] = [
            f"Recommended roles to apply: {top_str}"
        ]
    ai_guidance = generate_ai_intelligence_insights(
        extraction=structured_extraction,
        likely_role=likely_role,
        estimated_years=timeline_checks.get("estimated_years_experience"),
        job_alignment=job_alignment,
        consistency_data=consistency_data,
        impact_analysis=impact_analysis,
        ai_provider=ai_provider,
    )

    contact_detected = {k: v for k, v in contact.items() if v}
    contact_not_found = [k for k, v in contact.items() if not v]

    limitations: List[str] = [
        "Overall and dimension scores are uncalibrated rubric estimates; no independent human-reviewed global benchmark exists yet."
    ]
    if locale_status.get("limitation"):
        limitations.append(str(locale_status["limitation"]))
    if target_role and likely_role is None:
        limitations.append(
            f"Supplied target role '{target_role}' is absent from the configured taxonomy; preserved verbatim without force-mapping."
        )

    return {
        "mode": mode,
        "locale_status": locale_status,
        "resume_detection": detection,
        "overall_score": overall_score,
        "projected_score": projected_score,
        "projected_score_assumptions": proj_assumptions,
        "projected_score_breakdown": {
            "overall_score": overall_score,
            "projected_score": projected_score,
            "total_gain": round(projected_score - overall_score, 2),
            "per_suggestion_gains": [
                {"category": s["category"], "estimated_gain": s["estimated_gain"], "next_step": s["next_step"]}
                for s in suggestions
            ],
        },
        "score_ledger": score_ledger,
        "inferred_profile": {
            "supplied_target_role": target_role,
            "likely_role": likely_role,
            "confidence": role_conf,
            "top_roles": top_roles,
            "evidence": role_evidence,
            "abstention_reason": abstention_reason,
            "estimated_years_experience": timeline_checks["estimated_years_experience"],
            "experience_derivation": timeline_checks["derivation"],
        },
        "recommended_roles": recommended_roles,
        "extracted_entities": extracted_entities,
        "weighted_keywords": weighted_keywords,
        "job_alignment": job_alignment,
        "evidence_consistency": consistency_data,
        "education_analysis": education_analysis,
        "structure_audit": {
            "structure_score": structure_rating_res["structure_score"],
            "structure_rating": structure_rating_res["structure_rating"],
            "detected_sections": detected_sections,
            "missing_sections": missing_sections,
            "section_order": section_order,
            "section_stats": section_stats,
            "rule_breakdown": structure_rating_res["rule_breakdown"],
            "top_three_fixes": structure_rating_res["top_three_fixes"],
            "timeline_checks": timeline_checks,
            "out_of_place_date_flags": out_of_place_date_flags,
        },
        "impact_analysis": impact_analysis,
        "ocr_hygiene": {
            "raw_word_count": int(stats["raw_word_count"]),
            "word_count": word_count,
            "estimated_pages": actual_page_count if actual_page_count is not None else int(stats["estimated_pages"]),
            "page_count_label": "actual" if actual_page_count is not None else "estimated",
            "issues": ocr_issues,
            "cleanup_applied": stats["cleanup_applied"],
        },
        "contact_findings": {
            "detected": contact_detected,
            "not_found": contact_not_found,
        },
        "strengths": strengths,
        "gaps": gaps,
        "parsing_issues": parsing_issues,
        "inconsistencies": inconsistencies,
        "suggestions": suggestions,
        "ai_intelligence": {
            "provider_status": ai_provider.status(),
            "extraction_meta": extraction_meta,
            "structured_extraction": structured_extraction.model_dump(),
            "semantic_analysis": {
                "role_competency_matches": sem_role_matches,
                "jd_semantic_alignment": jd_sem_alignment,
                "semantic_skill_equivalences": sem_equivalences,
            },
            "ai_guidance": ai_guidance,
        },
        "versions": {
            "api_version": API_VERSION,
            "rubric_version": cfg.version,
            "taxonomy_version": tax.version,
            "locale_pack_version": str(loc_packs.get("version", "1.0.0")),
            "model_version": getattr(classifier, "model_version", "1.0.0"),
            "rag_kb_version": retriever.kb_version,
        },
        "sources": [locale_status.get("provenance", {})] if locale_status.get("provenance") else [],
        "limitations": limitations,
        "disclaimer": (
            "Designed for engineering resumes. Scores are uncalibrated rubric estimates (0-100) for resume parseability "
            "and evidence alignment—not hiring probabilities, and not comparable across different tools unless rubrics and calibration align."
        ),
    }
