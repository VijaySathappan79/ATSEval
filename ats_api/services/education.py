"""Descriptive, Non-Penalizing Education & Academic Record Analyzer."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .config_loader import get_default_education_scales_config

_DATE_RANGE_RE = re.compile(
    r"\b((?:(?:[A-Za-zÀ-ÖØ-öø-ÿ]{3,}\.?\s+)?(?:19|20)\d{2})\s*(?:-|–|—|to|bis|au|a)\s*(?:(?:[A-Za-zÀ-ÖØ-öø-ÿ]{3,}\.?\s+)?(?:19|20)\d{2}|Present|Current|Expected\s+(?:19|20)\d{2})|(?:19|20)\d{2})\b",
    re.I,
)


def _extract_grade_and_scale(line: str, scales_cfg: Dict[str, Any]) -> tuple[Optional[str], str]:
    """Preserve original grade & scale exactly as stated; never infer or convert scales."""
    for scale_name, s_data in scales_cfg.items():
        m = re.search(s_data["pattern"], line, re.I)
        if m:
            if scale_name == "unscaled_gpa_cgpa":
                return m.group(0).strip(), "unclassified"
            return m.group(0).strip(), scale_name
    # Check for unclassified bare Grade: X/Y pattern
    bare = re.search(r"(?:Grade|Score|GPA|CGPA)\s*[:=]\s*([A-Za-z0-9./+\-]+)", line, re.I)
    if bare:
        return bare.group(1).strip(), "unclassified"
    return None, "not_stated"


def analyze_education(
    education_text_lines: str,
    edu_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract education entries descriptively without penalizing missing grades or institution names."""
    cfg = edu_cfg or get_default_education_scales_config()
    quals = cfg.get("qualifications", {})
    scales_cfg = cfg.get("grading_scales", {})
    honors_terms = cfg.get("honors_terms", [])

    if not education_text_lines.strip():
        return {
            "entries": [],
            "informational_only": True,
            "note": "No education section detected. Academic interpretation is informational and does not establish candidate ability.",
        }

    lines = [ln.strip(" •▪●·-\t") for ln in education_text_lines.splitlines() if ln.strip()]
    entries: List[Dict[str, Any]] = []
    qual_keys = sorted(quals.keys(), key=len, reverse=True)
    qual_re = re.compile(r"\b(" + "|".join(re.escape(q) for q in qual_keys) + r")\b", re.I)

    # Group lines into entries whenever a qualification appears, or treat contiguous lines as one entry
    current_lines: List[str] = []
    groups: List[List[str]] = []
    for ln in lines:
        if qual_re.search(ln) and current_lines:
            groups.append(current_lines)
            current_lines = [ln]
        else:
            current_lines.append(ln)
    if current_lines:
        groups.append(current_lines)

    for grp in groups:
        block = " | ".join(grp)
        q_match = qual_re.search(block)
        qual_raw = q_match.group(1) if q_match else None
        qual_meta = next((quals[k] for k in qual_keys if qual_raw and k.casefold() == qual_raw.casefold()), None)

        # Field of study (e.g. "B.Tech in Computer Science")
        field_m = re.search(r"\b(?:in|of)\s+([A-Za-zÀ-ÖØ-öø-ÿ& ]{3,45}?)(?=\s*(?:,|at|-|\(|from|\||$))", block, re.I)
        field = field_m.group(1).strip() if field_m else None

        # Institution (e.g. University / College / Institute / School)
        inst_m = re.search(r"\b([A-Za-zÀ-ÖØ-öø-ÿ0-9.& ]{2,50}(?:University|College|Institute|School|Academy|TU\s+[A-Za-zÀ-ÖØ-öø-ÿ]+))\b", block, re.I)
        institution = inst_m.group(1).strip() if inst_m else None

        dates = [m.group(0).strip() for m in _DATE_RANGE_RE.finditer(block)]
        grade_stated, grading_scale = _extract_grade_and_scale(block, scales_cfg)

        honors = [h for h in honors_terms if re.search(r"\b" + re.escape(h) + r"\b", block, re.I)]

        coursework: List[str] = []
        cw_m = re.search(r"(?:Relevant\s+)?Coursework\s*[:\-]\s*([^|\n]+)", block, re.I)
        if cw_m:
            coursework = [c.strip() for c in re.split(r"[,;]", cw_m.group(1)) if c.strip()]

        entries.append({
            "qualification": qual_raw,
            "qualification_level": qual_meta["level"] if qual_meta else None,
            "regional_convention": qual_meta["region"] if qual_meta else None,
            "field_of_study": field,
            "institution": institution,
            "dates": dates[:2],
            "grade_stated": grade_stated,
            "grading_scale": grading_scale,
            "honors": honors,
            "relevant_coursework": coursework,
        })

    return {
        "entries": entries,
        "informational_only": True,
        "note": "Academic interpretation is informational and does not establish candidate ability. Grades are preserved as stated without cross-scale conversion.",
    }
