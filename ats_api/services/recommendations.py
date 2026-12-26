"""Grounded Strengths, Gaps, Parsing Issues, Inconsistencies, and Structured Recommendations."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Dict, List, Optional, Tuple

from .config_loader import ScoringConfig, get_default_scoring_config
from .providers import KnowledgeRetrieverProvider
from .rag import get_rag_retriever


def _r2(val: float) -> float:
    return float(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def build_recommendations(
    mode: str,
    flat_text: str,
    likely_role: Optional[str],
    ledger: Dict[str, Dict[str, object]],
    overall_score: float,
    detected_sections: List[str],
    missing_sections: List[str],
    contact: Dict[str, Optional[str]],
    timeline_checks: Dict[str, object],
    weighted_keywords: List[Dict[str, object]],
    stuffed_keywords: List[str],
    impact_analysis: Dict[str, object],
    bullet_diagnostics: Dict[str, object],
    consistency_data: Dict[str, object],
    ocr_issues: List[str],
    word_count: int,
    job_alignment: Optional[Dict[str, object]] = None,
    top_n: int = 10,
    scoring_cfg: Optional[ScoringConfig] = None,
    rag_retriever: Optional[KnowledgeRetrieverProvider] = None,
) -> Tuple[List[str], List[str], List[str], List[str], List[Dict[str, object]], float, List[str]]:
    """Produce distinct strengths, gaps, parsing_issues, inconsistencies, structured suggestions, and projected_score."""
    cfg = scoring_cfg or get_default_scoring_config()
    rag = rag_retriever or get_rag_retriever()
    mode_w = cfg.mode_weights.get(mode, {})
    st_cfg = cfg.structure_weights
    imp_cfg = cfg.impact_weights
    kw_cfg = cfg.keyword_weights
    rd_cfg = cfg.readability_weights

    def _w(dim: str) -> float:
        return float(mode_w.get(dim, "0.0"))

    def _rag_sources(query: str, category: str) -> List[str]:
        docs = rag.retrieve(query, role=likely_role, category=category, top_k=1)
        if not docs:
            docs = rag.retrieve(query, role=None, category=None, top_k=1)
        return [f"{d['source_id']} - {d['title']}" for d in docs]

    # 1. Strengths
    strengths: List[str] = []
    core_sections = list(st_cfg["core_sections"])
    present_core = [s for s in core_sections if s in detected_sections]
    if len(present_core) >= max(1, len(core_sections) - 1):
        strengths.append(f"Clear section structure: {len(present_core)}/{len(core_sections)} core sections detected ({', '.join(present_core)}).")
    if all(contact.get(f) for f in st_cfg.get("required_contact_fields", ["email", "phone"])):
        strengths.append("Essential contact details (email and phone) are present and parseable.")
    if len(weighted_keywords) >= 5:
        strengths.append(f"Matched {len(weighted_keywords)} configured technical/domain keywords.")
    if impact_analysis["quantified_bullets_count"] >= 2:
        strengths.append(f"Includes {impact_analysis['quantified_bullets_count']} quantified achievement bullet(s).")
    if len(impact_analysis["strong_action_verbs_found"]) >= 3:
        strengths.append(f"Uses strong action verbs ({', '.join(impact_analysis['strong_action_verbs_found'][:5])}).")
    if not ocr_issues:
        strengths.append("Clean OCR text with no formatting or wrap artifacts detected.")

    # 2. Distinct Gaps, Parsing Issues, Inconsistencies
    gaps: List[str] = []
    missing_core = [s for s in core_sections if s in missing_sections]
    if missing_core:
        gaps.append(f"Missing core section(s): {', '.join(missing_core)}.")
    req_missing_contact = [f for f in st_cfg.get("required_contact_fields", ["email", "phone"]) if not contact.get(f)]
    if req_missing_contact:
        gaps.append(f"Missing required contact detail(s): {', '.join(req_missing_contact)}.")
    if job_alignment and job_alignment.get("missing_requirements"):
        top_jd_miss = [m["keyword"] for m in job_alignment["missing_requirements"][:5]]
        gaps.append(f"Unmatched job-description requirement(s): {', '.join(top_jd_miss)}.")

    parsing_issues = list(ocr_issues)
    inconsistencies = list(consistency_data.get("observations", []))

    # 3. Grounded Suggestions with Rubric-Aligned Gains
    suggestions: List[Dict[str, object]] = []

    # Impact: quantified bullets
    q_count = int(impact_analysis["quantified_bullets_count"])
    unquantified = int(bullet_diagnostics.get("unquantified_bullets_count", 0))
    q_cap = float(imp_cfg["quantified_bullets_cap"])
    q_per = float(imp_cfg["points_per_quantified_bullet"])
    target_q = int(q_cap // q_per) if q_per > 0 else 4
    if q_count < target_q and (q_count == 0 or unquantified > 0):
        pts = min(q_cap, target_q * q_per) - min(q_cap, q_count * q_per)
        gain = _r2(pts * _w("impact_execution"))
        if gain > 0:
            weak_sample = impact_analysis["weak_phrases_found"][0] if impact_analysis["weak_phrases_found"] else "existing experience bullets"
            suggestions.append({
                "priority": "high" if q_count <= 1 else "medium",
                "category": "impact_execution",
                "estimated_gain": gain,
                "target_section": "experience",
                "evidence_and_root_cause": f"Detected {q_count} quantified bullet(s) and {unquantified} unquantified bullet(s).",
                "next_step": "If truthful and available, add measurable outcomes (%, latency, cost, or scale) to bullets lacking metrics.",
                "example_rewrite": f"Example only (not a factual claim): Replace '{weak_sample}' with 'Engineered <system> using <observed stack>, reducing <metric> by [add verified result if available]'.",
                "rag_sources": _rag_sources("quantified achievements metrics", "impact"),
            })

    # Impact: weak phrases (include grounded rewrite using the candidate's actual weak bullet)
    weak_list = impact_analysis["weak_phrases_found"]
    strong_count = len(impact_analysis["strong_action_verbs_found"])
    if weak_list or strong_count < 4:
        w_rec = min(float(imp_cfg["weak_phrase_penalty_cap"]), len(weak_list) * float(imp_cfg["penalty_per_weak_phrase"]))
        v_rec = max(0.0, min(float(imp_cfg["strong_verbs_cap"]), 4 * float(imp_cfg["points_per_strong_verb"])) - min(float(imp_cfg["strong_verbs_cap"]), strong_count * float(imp_cfg["points_per_strong_verb"])))
        gain = _r2((w_rec + v_rec) * _w("impact_execution"))
        if gain > 0:
            weak_rewrite = None
            if weak_list:
                # Find the actual sentence/bullet containing the weak phrase without inventing facts
                import re
                m = re.search(r"[^.!?\n]*\b" + re.escape(weak_list[0]) + r"\b[^.!?\n]*", flat_text, re.I)
                if m:
                    orig = m.group(0).strip()[:120]
                    stripped_weak = re.sub(r"\b" + re.escape(weak_list[0]) + r"\b", "", orig, flags=re.I).strip(" ,:-")
                    weak_rewrite = f"Example only (not a factual claim): Before: '{orig}' -> After: 'Engineered/Maintained {stripped_weak} [add verified result if available]'."
            suggestions.append({
                "priority": "high" if weak_list else "medium",
                "category": "impact_execution",
                "estimated_gain": gain,
                "target_section": "experience",
                "evidence_and_root_cause": f"Found weak/passive phrasing ({', '.join(weak_list)}) and {strong_count} strong action verb(s)." if weak_list else f"Only {strong_count} strong action verb(s) detected.",
                "next_step": "Start achievement bullets with ownership verbs (e.g., 'architected', 'implemented', 'optimized') that accurately reflect your contribution.",
                "example_rewrite": weak_rewrite,
                "rag_sources": _rag_sources("strong action verbs passive phrases", "impact"),
            })

    # JD Alignment suggestions in job_description mode
    if mode == "job_description" and job_alignment and job_alignment.get("missing_requirements"):
        top_miss = job_alignment["missing_requirements"][:5]
        jd_gain = _r2(sum(float(m["potential_gain"]) for m in top_miss) * _w("role_alignment"))
        if jd_gain > 0:
            kws_str = ", ".join(m["keyword"] for m in top_miss)
            suggestions.append({
                "priority": "high",
                "category": "role_alignment",
                "estimated_gain": jd_gain,
                "target_section": "skills_or_experience",
                "evidence_and_root_cause": f"Job description includes requirements not found in resume text: {kws_str}.",
                "next_step": f"If you have verified experience with {kws_str}, add concrete examples in Experience/Projects and Skills.",
                "example_rewrite": None,
                "rag_sources": _rag_sources("cross-validated skill placement", "keywords"),
            })

    # Evidence consistency
    uncorroborated = consistency_data.get("uncorroborated_skills", [])
    if uncorroborated:
        gain = _r2(max(0.0, 100.0 - float(ledger["evidence_consistency"]["score"])) * 0.5 * _w("evidence_consistency"))
        if gain > 0:
            shown = ", ".join(uncorroborated[:5])
            extra = f" (+{len(uncorroborated) - 5} more)" if len(uncorroborated) > 5 else ""
            suggestions.append({
                "priority": "medium",
                "category": "evidence_consistency",
                "estimated_gain": gain,
                "target_section": "experience",
                "evidence_and_root_cause": f"Skills listed only in 'skills' without project/experience evidence ({len(uncorroborated)} total): {shown}{extra}.",
                "next_step": "Where accurate, reference how you applied these skills inside Experience or Projects bullets.",
                "example_rewrite": None,
                "rag_sources": _rag_sources("cross-validated skill placement", "keywords"),
            })

    # Missing core sections
    if missing_core:
        pts_per_sec = 75.0 / max(1, len(core_sections))
        gain = _r2(len(missing_core) * pts_per_sec * _w("structure_timeline"))
        suggestions.append({
            "priority": "high" if len(missing_core) >= 2 else "medium",
            "category": "structure_timeline",
            "estimated_gain": gain,
            "target_section": missing_core[0],
            "evidence_and_root_cause": f"Missing core section(s): {', '.join(missing_core)}.",
            "next_step": f"Add clearly labeled section header(s) for {', '.join(s.title() for s in missing_core)} if applicable to your background.",
            "example_rewrite": None,
            "rag_sources": _rag_sources("standard ATS section headings", "structure"),
        })

    # Missing required contact details
    if req_missing_contact:
        gain = _r2(len(req_missing_contact) * float(st_cfg.get("contact_points_per_required", 35.0)) * _w("contact_completeness"))
        suggestions.append({
            "priority": "high",
            "category": "contact_completeness",
            "estimated_gain": gain,
            "target_section": "header",
            "evidence_and_root_cause": f"Required contact item(s) not detected: {', '.join(req_missing_contact)}.",
            "next_step": f"Add a valid {', '.join(req_missing_contact)} in the resume header.",
            "example_rewrite": None,
            "rag_sources": _rag_sources("contact linkedin github email", "structure"),
        })

    # OCR hygiene
    if ocr_issues:
        ocr_rec = min(float(rd_cfg["ocr_penalty_cap"]), len(ocr_issues) * float(rd_cfg["penalty_per_ocr_issue"]))
        gain = _r2(ocr_rec * _w("ocr_hygiene"))
        suggestions.append({
            "priority": "medium",
            "category": "ocr_hygiene",
            "estimated_gain": gain,
            "target_section": "document",
            "evidence_and_root_cause": f"Detected {len(ocr_issues)} OCR/parsing issue(s): {ocr_issues[0]}",
            "next_step": "Fix broken hyphenated wraps, multi-column extraction gaps, or stray symbols in the source document.",
            "example_rewrite": None,
            "rag_sources": _rag_sources("OCR layout cleanliness", "ocr_hygiene"),
        })

    if stuffed_keywords:
        s_rec = min(float(kw_cfg["stuffing_penalty_cap"]), len(stuffed_keywords) * float(kw_cfg["stuffing_penalty_per_term"]))
        suggestions.append({
            "priority": "medium",
            "category": "skill_depth",
            "estimated_gain": _r2(s_rec * _w("skill_depth")),
            "target_section": "skills",
            "evidence_and_root_cause": f"High repetition (>= {kw_cfg['stuffing_threshold']}x) detected for: {', '.join(stuffed_keywords)}.",
            "next_step": "Replace repetitive keyword mentions with concise, varied technical context.",
            "example_rewrite": None,
            "rag_sources": [],
        })

    suggestions.sort(key=lambda s: -float(s["estimated_gain"]))

    # Cap each suggestion's estimated_gain so per-dimension gains never exceed actual remaining headroom
    remaining_headroom = {
        dim: max(0.0, (100.0 - float(entry["score"])) * float(entry["weight"]))
        for dim, entry in ledger.items()
        if entry["score"] is not None
    }
    capped_suggestions: List[Dict[str, object]] = []
    for s in suggestions:
        cat = str(s["category"])
        if cat in remaining_headroom:
            allowed = _r2(min(float(s["estimated_gain"]), remaining_headroom[cat]))
            if allowed <= 0.0:
                continue
            s["estimated_gain"] = allowed
            remaining_headroom[cat] = max(0.0, remaining_headroom[cat] - allowed)
        capped_suggestions.append(s)

    selected = capped_suggestions[:top_n] if top_n > 0 else []

    raw_total_gain = sum(float(s["estimated_gain"]) for s in selected)
    max_realistic_gain = min(15.0, max(0.0, 100.0 - overall_score))
    if raw_total_gain > max_realistic_gain and raw_total_gain > 0:
        scale_g = max_realistic_gain / raw_total_gain
        for s in selected:
            s["estimated_gain"] = _r2(float(s["estimated_gain"]) * scale_g)
        raw_total_gain = sum(float(s["estimated_gain"]) for s in selected)

    projected_score = min(100.0, _r2(overall_score + raw_total_gain))
    assumptions = [
        "Hypothetical estimate: projected score sums rubric-derived gains for the selected applicable suggestions and caps at 100.00.",
        "Assumes all added skills, metrics, and sections reflect truthful candidate experience.",
        "Scores are heuristic engineering-resume indicators, not probabilities of passing an ATS or being hired.",
    ]
    return strengths, gaps, parsing_issues, inconsistencies, selected, projected_score, assumptions
