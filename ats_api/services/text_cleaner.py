"""OCR text cleanup, normalization, and hygiene diagnostics."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Tuple

_MOJIBAKE = {
    "â€“": "–",
    "â€”": "—",
    "â€™": "’",
    "â€˜": "‘",
    "â€œ": "“",
    "â€": "”",
    "â€¢": "•",
    "â€¦": "…",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬀ": "ff",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "\ufffd": " ",
}

_KNOWN_CAMEL = {
    "fastapi", "postgresql", "typescript", "javascript", "pytorch", "tensorflow",
    "graphql", "nodejs", "github", "gitlab", "linkedin", "devops", "mongodb",
    "mysql", "pyspark", "scikit", "xgboost", "lightgbm", "huggingface", "langchain",
    "bitbucket", "powerbi", "peoplesoft", "salesforce", "microservices", "kubernetes",
}


def clean_ocr_text(text: str) -> Tuple[str, Dict[str, object]]:
    """Normalize OCR text, preserve technical tokens/URLs/contacts, and report hygiene issues."""
    original_chars = len(text)
    issues: List[str] = []

    # 1. Detect broken hyphenated line wraps / OCR splits (e.g. 'architec-\nture', 'micro- services', 'Solu- tions')
    hyphen_wraps = re.findall(r"[A-Za-z]{2,}[-‐‑]\s+[a-z]{2,}", text)
    for wrap in hyphen_wraps[:4]:
        snippet = re.sub(r"\s+", " ", wrap)
        issues.append(f"Broken hyphenated line wrap near '{snippet}'")

    # 2. Detect mojibake / ligature artifacts
    mojibake_hits = [bad for bad in _MOJIBAKE if bad in text]
    if mojibake_hits:
        issues.append(f"Encoding/ligature artifacts repaired ({len(mojibake_hits)} pattern(s))")

    # 3. Detect stray symbols
    stray_unicode = re.findall(r"[^\w\s+#./&@%:$₹€£,()\[\]•▪●·–—'\"\\?!*;=|\-]", text)
    if stray_unicode:
        sample = "".join(sorted(set(stray_unicode))[:6])
        issues.append(f"Stray or unrecognized symbols detected: {sample}")

    # 4. Detect possible multi-column layout extraction artifacts (wide internal gaps)
    raw_lines = text.splitlines()
    column_gap_lines = sum(1 for ln in raw_lines if re.search(r"\S\s{4,}\S", ln.strip()))
    if column_gap_lines >= 2:
        issues.append(f"Possible multi-column layout extraction artifacts ({column_gap_lines} line(s) with wide gaps)")

    # 5. Detect excessive consecutive blank lines / whitespace
    if re.search(r"\n\s*\n\s*\n\s*\n", text):
        issues.append("Excessive blank lines / whitespace detected")

    # 6. Detect short or garbled lines
    short_lines = [
        ln.strip() for ln in raw_lines
        if ln.strip() and len(ln.strip()) < 4 and not re.match(r"^[•▪●·\-*\d.|]+$", ln.strip())
    ]
    if short_lines:
        issues.append(f"Short or fragmented lines detected ({len(short_lines)} line(s))")

    # 7. Detect fused words / missing space after punctuation
    fused_punct = re.findall(r"[a-z]{3,},[A-Za-z]{3,}", text)
    if fused_punct:
        issues.append(f"Missing space after punctuation near '{fused_punct[0]}'")

    fused_words = [
        w for w in re.findall(r"\b[a-z]{24,}\b", text)
        if w.lower() not in _KNOWN_CAMEL
    ]
    if fused_words:
        issues.append(f"Possible fused words without spaces near '{fused_words[0][:28]}'")

    # 8. Detect unreadable / non-alphanumeric-heavy text
    alnum_count = sum(1 for ch in text if ch.isalnum())
    if original_chars > 0 and (alnum_count / original_chars) < 0.40:
        issues.append("Low alphanumeric ratio; text may contain unreadable OCR noise")

    # Apply normalization
    cleaned = text
    for bad, good in _MOJIBAKE.items():
        cleaned = cleaned.replace(bad, good)
    cleaned = unicodedata.normalize("NFKC", cleaned)

    # Join words split across line breaks or OCR spaces while preserving meaningful inline hyphens
    cleaned, _ = re.subn(r"(?<=[A-Za-z]{2})[-‐‑]\s+(?=[a-z]{2,})", "", cleaned)

    cleaned_lines: List[str] = []
    for ln in cleaned.splitlines():
        ln = ln.replace("\u00a0", " ")
        ln = re.sub(r"[^\w\s+#./&@%:$₹€£,()\[\]•▪●·–—'\"\\?!*;=|\-]", " ", ln, flags=re.UNICODE)
        ln = re.sub(r"\s+", " ", ln).strip()
        if ln:
            cleaned_lines.append(ln)

    # Join wrapped continuation lines (e.g. bullet wraps or mid-sentence OCR wraps) before section/bullet splitting
    from .config_loader import get_default_domain_taxonomy

    header_terms = [
        re.escape(term)
        for vocab in get_default_domain_taxonomy().section_vocabularies.values()
        for term in vocab.get("header_terms", [])
    ]
    header_alt = "|".join(sorted(header_terms, key=len, reverse=True))
    joined_lines: List[str] = []
    _bullet_start = re.compile(r"^[•▪●·\-*]\s+")
    _all_caps_or_header = re.compile(
        rf"^(?:[A-Z][A-Z\s&/]{{2,35}}|(?:{header_alt})[:\-]?)$",
        re.I,
    )
    for ln in cleaned_lines:
        if (
            joined_lines
            and not _bullet_start.match(ln)
            and not _all_caps_or_header.match(ln)
            and not _all_caps_or_header.match(joined_lines[-1])
            and not re.search(r"[@|]|https?://", ln)
            and (
                ln[0].islower()
                or (_bullet_start.match(joined_lines[-1]) and not re.search(r"[.!?]$", joined_lines[-1]) and not re.search(r"\b(?:19|20)\d{2}\b", ln))
            )
        ):
            joined_lines[-1] = joined_lines[-1] + " " + ln
        else:
            joined_lines.append(ln)

    line_preserved = "\n".join(joined_lines)

    flat = re.sub(r"\r?\n+", " ", cleaned)
    flat = flat.replace("\u00a0", " ")
    flat = re.sub(r"[^\w\s+#./&@%:$₹€£,:;|()\-]", " ", flat, flags=re.UNICODE)
    flat = re.sub(r"(?<!\w)[•▪●·]+", " ", flat)
    flat = re.sub(r"\s+", " ", flat).strip()

    raw_word_count = len(text.split()) if text.strip() else 0
    cleanup_applied: List[str] = []
    if mojibake_hits:
        cleanup_applied.append("repaired_mojibake_or_ligatures")
    if hyphen_wraps:
        cleanup_applied.append("joined_hyphenated_line_wraps")
    if len(flat) != original_chars:
        cleanup_applied.append("normalized_whitespace_and_punctuation")

    word_count = len(flat.split()) if flat else 0
    stats = {
        "character_count": len(flat),
        "raw_word_count": raw_word_count,
        "word_count": word_count,
        "original_character_count": original_chars,
        "estimated_pages": max(1, round(word_count / 475)) if word_count else 0,
        "line_count": len(raw_lines),
        "reading_time_minutes": round(word_count / 200.0, 1) if word_count else 0.0,
        "issues": issues,
        "cleanup_applied": cleanup_applied,
        "line_preserved_text": line_preserved,
    }
    return flat, stats
