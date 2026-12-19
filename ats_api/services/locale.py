"""Locale Detection, Multilingual Section/Month Resolution, and Unsupported-Locale Guardrails."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from .config_loader import DomainTaxonomy, get_default_locale_packs


def detect_locale(
    text: str,
    supplied_locale: Optional[str] = None,
    supplied_region: Optional[str] = None,
    locale_packs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve or conservatively detect language/locale without inferring sensitive traits."""
    packs = locale_packs or get_default_locale_packs()
    langs = packs.get("languages", {})
    supported = set(packs.get("supported_locales", list(langs.keys())))
    provenance = packs.get("provenance", {})

    if supplied_locale and supplied_locale.strip():
        lang_code = supplied_locale.strip().split("-")[0].split("_")[0].lower()
        region_code = supplied_region or (supplied_locale.split("-")[1].upper() if "-" in supplied_locale else None)
        is_supported = lang_code in supported
        return {
            "language": lang_code,
            "region": region_code,
            "status": "supported" if is_supported else "unsupported",
            "confidence": 1.0,
            "source": "user_supplied",
            "limitation": None if is_supported else f"Locale '{supplied_locale}' is not in configured locale packs; running safe partial analysis.",
            "provenance": provenance,
        }

    # Check for non-Latin scripts (e.g. Devanagari, CJK, Arabic, Cyrillic)
    if re.search(r"[\u0900-\u097F\u4E00-\u9FFF\u3040-\u30FF\u0600-\u06FF\u0400-\u04FF]", text):
        return {
            "language": "non_latin_or_unsupported",
            "region": supplied_region,
            "status": "unsupported",
            "confidence": 0.85,
            "source": "detected_script",
            "limitation": "Non-Latin script detected and not yet covered by configured locale packs; running safe partial analysis.",
            "provenance": provenance,
        }

    tokens = set(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", text.casefold()))
    if len(tokens) < 6:
        return {
            "language": "unknown",
            "region": supplied_region,
            "status": "unknown",
            "confidence": 0.0,
            "source": "insufficient_text",
            "limitation": "Insufficient text to determine language reliably.",
            "provenance": provenance,
        }

    scores: List[tuple[str, int]] = []
    for code, data in langs.items():
        markers = set(m.casefold() for m in data.get("markers", []))
        hits = len(tokens & markers)
        scores.append((code, hits))
    scores.sort(key=lambda x: -x[1])

    best_code, best_hits = scores[0]
    second_hits = scores[1][1] if len(scores) > 1 else 0
    if best_hits < 2 or best_hits == second_hits:
        return {
            "language": "unknown",
            "region": supplied_region,
            "status": "unknown",
            "confidence": 0.3,
            "source": "ambiguous",
            "limitation": "Language markers were ambiguous or below confidence threshold.",
            "provenance": provenance,
        }

    conf = round(min(0.98, 0.5 + 0.1 * best_hits), 2)
    return {
        "language": best_code,
        "region": supplied_region,
        "status": "supported" if best_code in supported else "unsupported",
        "confidence": conf,
        "source": "detected",
        "limitation": None,
        "provenance": provenance,
    }


def merge_multilingual_vocabularies(
    taxonomy: DomainTaxonomy,
    locale_packs: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, int]]:
    """Merge base DomainTaxonomy section vocabularies with all configured locale packs."""
    packs = locale_packs or get_default_locale_packs()
    merged_sec: Dict[str, Dict[str, List[str]]] = {
        sec: {
            "header_terms": list(vocab["header_terms"]),
            "inline_terms": list(vocab["inline_terms"]),
        }
        for sec, vocab in taxonomy.section_vocabularies.items()
    }
    merged_months: Dict[str, int] = {}

    for lang_data in packs.get("languages", {}).values():
        for sec, h_list in lang_data.get("section_headings", {}).items():
            if sec not in merged_sec:
                merged_sec[sec] = {"header_terms": [], "inline_terms": []}
            for h in h_list:
                if h not in merged_sec[sec]["header_terms"]:
                    merged_sec[sec]["header_terms"].append(h)
                if h not in merged_sec[sec]["inline_terms"]:
                    merged_sec[sec]["inline_terms"].append(h)
        for m_name, m_num in lang_data.get("months", {}).items():
            merged_months[m_name.casefold()] = int(m_num)

    return merged_sec, merged_months
