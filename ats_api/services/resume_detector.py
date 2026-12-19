"""Pre-Scoring Resume Detection (4-Signal Gate + Job-Description Rejection)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .config_loader import DomainTaxonomy, get_default_domain_taxonomy, get_default_structure_rating_config
from .entities import count_term, extract_contact_details


def detect_resume(
    raw_text: str,
    flat_text: str,
    detected_sections: List[str],
    extracted_entities: Dict[str, List[str]],
    taxonomy: Optional[DomainTaxonomy] = None,
    structure_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run 4-signal resume detection and JD rejection before any scoring."""
    cfg = (structure_cfg or get_default_structure_rating_config())["resume_detection"]
    tax = taxonomy or get_default_domain_taxonomy()
    word_count = len(flat_text.split()) if flat_text.strip() else 0

    # 1. Reject empty or < min_words (30 words)
    min_words = int(cfg.get("min_words", 30))
    if word_count < min_words:
        return {
            "is_resume": False,
            "status": "rejected",
            "signals_found": 0,
            "signals": {},
            "message": "This is not a resume.",
            "reason": f"Input has {word_count} word(s), below the minimum of {min_words} words.",
            "warning": None,
        }

    # 2. Reject job descriptions
    low_text = flat_text.casefold()
    for phrase in cfg.get("jd_rejection_phrases", []):
        if phrase.casefold() in low_text:
            return {
                "is_resume": False,
                "status": "rejected",
                "signals_found": 0,
                "signals": {},
                "message": "This is not a resume.",
                "reason": f"Input appears to be a job description (matched phrase: '{phrase}').",
                "warning": None,
            }

    # 3. Evaluate the 4 resume signals
    contact = extract_contact_details(raw_text)
    has_email_or_phone = bool(contact.get("email") or contact.get("phone"))

    min_headings = int(cfg.get("min_headings", 2))
    has_two_headings = len(detected_sections) >= min_headings

    has_degree_or_job = bool(
        extracted_entities.get("DEGREE")
        or extracted_entities.get("DESIGNATION")
        or re.search(r"\b(?:19|20)\d{2}\s*(?:-|–|—|to)\s*(?:(?:19|20)\d{2}|Present|Current)\b", raw_text, re.I)
    )

    min_skills = int(cfg.get("min_skills", 2))
    skill_hits = len(extracted_entities.get("SKILL", []))
    if skill_hits < min_skills:
        # Fallback count against taxonomy
        skill_hits = sum(1 for t in tax.all_skills if count_term(flat_text, t) > 0)
    has_skills_list = skill_hits >= min_skills or ("skills" in detected_sections)

    signals = {
        "email_or_phone": has_email_or_phone,
        "at_least_two_headings": has_two_headings,
        "degree_or_job_entry": has_degree_or_job,
        "skills_list": has_skills_list,
    }
    signals_found = sum(1 for v in signals.values() if v)
    missing_signals = [k for k, v in signals.items() if not v]

    if signals_found >= int(cfg.get("continue_signals", 3)):
        return {
            "is_resume": True,
            "status": "accepted",
            "signals_found": signals_found,
            "signals": signals,
            "message": "Resume detected.",
            "reason": f"{signals_found}/4 resume signals detected.",
            "warning": None,
        }

    if signals_found >= int(cfg.get("warn_signals", 2)):
        return {
            "is_resume": True,
            "status": "warning",
            "signals_found": signals_found,
            "signals": signals,
            "message": "This may not be a resume",
            "reason": f"Only {signals_found}/4 resume signals detected (missing: {', '.join(missing_signals)}).",
            "warning": "This may not be a resume",
        }

    return {
        "is_resume": False,
        "status": "rejected",
        "signals_found": signals_found,
        "signals": signals,
        "message": "This is not a resume.",
        "reason": f"Only {signals_found}/4 resume signals detected (missing: {', '.join(missing_signals)}).",
        "warning": None,
    }
