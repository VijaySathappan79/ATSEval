"""Configurable 7-Axis Evaluation, JD Matching, Evidence Consistency, and Decimal Ledger."""

from __future__ import annotations

import re
from decimal import Decimal, ROUND_HALF_UP
from typing import Dict, List, Optional, Tuple

from .config_loader import (
    DomainTaxonomy,
    RAGKnowledgeBase,
    ScoringConfig,
    get_default_domain_taxonomy,
    get_default_rag_kb,
    get_default_scoring_config,
)
from .entities import count_term, norm_token, strip_interest_clauses

QUANTIFIED_RE = re.compile(
    r"(?:"
    r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\+?"
    r"|\b\d+(?:\.\d+)?\s*%"
    r"|\b\d+(?:\.\d+)?\s*(?:percent|x|ms|s|sec|seconds?|min|minutes?|hrs?|hours?|days?|weeks?|months?|MB|GB|TB|RPS|QPS)\b"
    r"|\b(?:F1|AUC|ROC-AUC|BLEU|accuracy)\s*(?:of|:|=)?\s*\d+(?:\.\d+)?\b"
    r"|\b\d+(?:\.\d+)?\s*(?:F1|AUC)\b"
    r"|(?:₹|\$|€|£)\s*\d+(?:,\d{3})*(?:\.\d+)?\s*[kmbKlL]?"
    r"|\b\d+(?:,\d{3})*(?:\.\d+)?\s*[kKmMbB]\+?\s*(?:users?|clients?|requests?|reqs?|rps|rows?|records?|transactions?|customers?|downloads?|items?|queries?)?\b"
    r"|\b(?:across\s+)?\d+\+?\s+(?:users?|clients?|projects?|repositories|repos|services?|apis?|endpoints?|microservices?|engineers?|teams?|team\s+members?|items?|tickets?|pages?|queries?|orders?|records?|test\s+cases?|bugs?|defects?|scenarios?)\b"
    r")",
    re.I,
)

_VERSION_OR_DATE_RE = re.compile(
    r"\bv\d+(?:\.\d+)+\b|\b(?:19|20)\d{2}\s*(?:-|–|—|to)\s*(?:(?:19|20)\d{2}|Present|Current)\b",
    re.I,
)

_REQUIRED_RE = re.compile(r"\b(required|must have|must-have|minimum qualification|essential|mandatory)\b", re.I)
_PREFERRED_RE = re.compile(r"\b(preferred|nice to have|bonus|desirable|plus)\b", re.I)


def _round2(val: Decimal | float) -> float:
    return float(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def segment_sections(
    line_preserved_text: str,
    flat_text: str,
    taxonomy: Optional[DomainTaxonomy] = None,
    section_vocab_override: Optional[Dict[str, Dict[str, List[str]]]] = None,
) -> Tuple[Dict[str, str], List[str], List[str], Dict[str, Dict[str, int]], List[str], List[str], Dict[str, str]]:
    """Detect resume sections, ordering, per-section counts, and explicit standalone headers."""
    tax = taxonomy or get_default_domain_taxonomy()
    sec_vocab = section_vocab_override or tax.section_vocabularies
    section_order = list(sec_vocab.keys())

    header_patterns: Dict[str, re.Pattern] = {}
    inline_patterns: Dict[str, str] = {}
    for sec, vocab in sec_vocab.items():
        h_alts = "|".join(re.escape(t) for t in sorted(vocab["header_terms"], key=len, reverse=True))
        i_alts = "|".join(re.escape(t) for t in sorted(vocab["inline_terms"], key=len, reverse=True))
        header_patterns[sec] = re.compile(rf"^(?:{h_alts})\b[:\-]*$", re.I)
        inline_patterns[sec] = rf"\b(?:{i_alts})\b"

    buffers: Dict[str, List[str]] = {sec: [] for sec in section_order}
    observed_order: List[str] = []
    explicit_headers: List[str] = []
    current: Optional[str] = None

    for line in line_preserved_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        matched_header = None
        if len(stripped) <= 45:
            for sec, pat in header_patterns.items():
                if pat.match(stripped):
                    matched_header = sec
                    break
        if matched_header:
            current = matched_header
            if matched_header not in observed_order:
                observed_order.append(matched_header)
            if matched_header not in explicit_headers:
                explicit_headers.append(matched_header)
            continue
        if current is not None:
            buffers[current].append(stripped)
        elif (
            len(stripped.split()) >= 8
            and not re.search(r"[@|]|https?://|\+?\d[\d\s\-]{7,}", stripped)
        ):
            # Implicit summary prose before any explicit section heading
            buffers["summary"].append(stripped)

    section_texts: Dict[str, str] = {}
    line_preserved_sections: Dict[str, str] = {}
    detected: List[str] = []
    missing: List[str] = []
    section_stats: Dict[str, Dict[str, int]] = {}
    for sec in section_order:
        joined = " ".join(buffers[sec]).strip()
        line_preserved_sections[sec] = "\n".join(buffers[sec]).strip()
        inline_present = bool(re.search(inline_patterns[sec], flat_text, re.I))
        present = bool(joined) or inline_present
        section_texts[sec] = joined
        section_stats[sec] = {
            "word_count": len(joined.split()) if joined else 0,
            "char_count": len(joined),
        }
        if present:
            detected.append(sec)
            if sec not in observed_order:
                observed_order.append(sec)
        else:
            missing.append(sec)

    return section_texts, detected, missing, section_stats, observed_order, explicit_headers, line_preserved_sections


def compute_weighted_keywords(
    flat_text: str,
    section_texts: Dict[str, str],
    likely_role: Optional[str],
    taxonomy: Optional[DomainTaxonomy] = None,
    scoring_cfg: Optional[ScoringConfig] = None,
    rag_kb: Optional[RAGKnowledgeBase] = None,
    spacy_skills: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, object]], float, List[str]]:
    """Extract, categorize, and weight configured skills using longest-span deduplication."""
    tax = taxonomy or get_default_domain_taxonomy()
    cfg = scoring_cfg or get_default_scoring_config()
    kb = rag_kb or get_default_rag_kb()
    kw_cfg = cfg.keyword_weights
    spacy_norm = {norm_token(s) for s in (spacy_skills or [])}

    core_norm = set()
    if likely_role and likely_role in kb.role_benchmarks:
        core_norm = {norm_token(k) for k in kb.role_benchmarks[likely_role].get("core_skills", [])}

    found: Dict[str, Dict[str, object]] = {}
    stuffed_keywords: List[str] = []

    terms_to_score: List[Tuple[str, str]] = [
        (t, tax.category_for(t) or "hard_skill") for t in tax.all_skills
    ]

    high_value_cats = set(kw_cfg["high_value_categories"])
    soft_mult = float(kw_cfg.get("soft_skill_multiplier", 0.55))
    domain_mult = float(kw_cfg.get("domain_concept_multiplier", 0.75))
    max_freq = int(kw_cfg["diminishing_returns_max_freq"])
    freq_step = float(kw_cfg["diminishing_returns_step"])
    stuffing_thresh = int(kw_cfg["stuffing_threshold"])

    # Exclude URLs/emails, interest clauses, and the interests section from skill keyword scoring
    masked_flat = re.sub(r"https?://\S+|\S+@\S+", " ", strip_interest_clauses(flat_text), flags=re.I)
    if section_texts.get("interests"):
        masked_flat = masked_flat.replace(section_texts["interests"], " ")
    masked_sections = {
        k: ("" if k == "interests" else re.sub(r"https?://\S+|\S+@\S+", " ", strip_interest_clauses(v), flags=re.I))
        for k, v in section_texts.items()
    }

    for term, cat in terms_to_score:
        freq = count_term(masked_flat, term)
        if freq == 0:
            for alias in tax.aliases.get(term.casefold(), []):
                freq += count_term(masked_flat, alias)
        if freq == 0:
            continue

        key = norm_token(term)
        if not key or key in found:
            continue

        sections_found: List[str] = []
        for sec, sec_text in masked_sections.items():
            if not sec_text:
                continue
            hits = count_term(sec_text, term)
            if hits == 0:
                for alias in tax.aliases.get(term.casefold(), []):
                    hits += count_term(sec_text, alias)
            if hits > 0:
                sections_found.append(sec)

        prefix = r"(?<!\w)" if term.startswith(".") else r"(?<![\w.])"
        span_pat = re.compile(prefix + re.escape(term) + r"(?!\w)", re.I)
        masked_flat = span_pat.sub(" ", masked_flat)
        for sec in sections_found:
            masked_sections[sec] = span_pat.sub(" ", masked_sections[sec])
        for alias in tax.aliases.get(term.casefold(), []):
            a_prefix = r"(?<!\w)" if alias.startswith(".") else r"(?<![\w.])"
            a_pat = re.compile(a_prefix + re.escape(alias) + r"(?!\w)", re.I)
            masked_flat = a_pat.sub(" ", masked_flat)
            for sec in sections_found:
                masked_sections[sec] = a_pat.sub(" ", masked_sections[sec])

        weight = 1.0
        if cat in high_value_cats:
            weight *= float(kw_cfg["high_value_multiplier"])
        elif cat == "soft_skill":
            weight *= soft_mult
        elif cat == "domain_concept":
            weight *= domain_mult

        if key in core_norm:
            weight *= float(kw_cfg["role_core_multiplier"])

        in_skills = "skills" in sections_found
        in_applied = "experience" in sections_found or "projects" in sections_found
        if in_skills and in_applied:
            weight *= float(kw_cfg["cross_validated_multiplier"])
        elif in_applied:
            weight *= float(kw_cfg["applied_only_multiplier"])
        elif in_skills:
            weight *= 0.55

        if freq >= stuffing_thresh:
            stuffed_keywords.append(term)

        effective_freq = min(freq, max_freq)
        raw_contrib = round(weight * (1.0 + freq_step * (effective_freq - 1)), 2)

        source = "spacy_and_taxonomy" if key in spacy_norm else "taxonomy"
        confidence = 0.95 if (in_skills and in_applied) else (0.88 if in_applied or key in spacy_norm else 0.78)

        found[key] = {
            "keyword": term,
            "category": cat,
            "weight": round(weight, 2),
            "frequency": freq,
            "sections_found": sections_found,
            "extraction_source": source,
            "confidence": confidence,
            "score_contribution": raw_contrib,
            "stuffing_flag": freq >= stuffing_thresh,
        }

    rows = sorted(
        found.values(),
        key=lambda r: (-float(r["score_contribution"]), -float(r["weight"]), str(r["keyword"]).casefold()),
    )

    total_raw = sum(float(r["score_contribution"]) for r in rows)
    target_raw = float(kw_cfg["target_raw_points"])
    stuffing_penalty = min(
        float(kw_cfg["stuffing_penalty_cap"]),
        len(stuffed_keywords) * float(kw_cfg["stuffing_penalty_per_term"]),
    )
    skill_depth_raw = (
        max(0.0, min(100.0, (total_raw / target_raw) * 100.0) - stuffing_penalty)
        if rows
        else 0.0
    )
    # Prevent keyword-list dumping from earning high scores without Experience/Projects usage
    tech_rows = [r for r in rows if str(r["category"]) in {"hard_skill", "tool_framework"}]
    if tech_rows:
        applied_tech = sum(
            1 for r in tech_rows
            if "experience" in r["sections_found"] or "projects" in r["sections_found"]
        )
        app_ratio = applied_tech / len(tech_rows)
        if applied_tech == 0:
            skill_depth_raw = min(skill_depth_raw, 52.0)
        elif app_ratio < 0.80:
            skill_depth_raw *= (0.72 + 0.28 * (app_ratio / 0.80))
    if skill_depth_raw > 80.0:
        skill_depth_raw = 80.0 + (skill_depth_raw - 80.0) * 0.72
    skill_depth_score = _round2(max(0.0, min(100.0, skill_depth_raw)))

    if total_raw > 0:
        scale = skill_depth_score / total_raw
        for r in rows:
            r["score_contribution"] = _round2(float(r["score_contribution"]) * scale)

    return rows, skill_depth_score, stuffed_keywords


def analyze_writing_impact(
    line_preserved_text: str,
    flat_text: str,
    taxonomy: Optional[DomainTaxonomy] = None,
    scoring_cfg: Optional[ScoringConfig] = None,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Analyze quantified bullets, strong/weak verbs, and bullet clarity."""
    tax = taxonomy or get_default_domain_taxonomy()
    cfg = scoring_cfg or get_default_scoring_config()
    imp_cfg = cfg.impact_weights

    strong_set = {v.casefold() for v in tax.action_verbs.get("strong", [])}
    weak_list = [p.casefold() for p in tax.action_verbs.get("weak_phrases", [])]

    bullets: List[str] = []
    for line in line_preserved_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if re.match(r"^[•▪●·\-*]\s+", s):
            bullets.append(re.sub(r"^[•▪●·\-*]\s+", "", s).strip())
        elif len(s.split()) >= 6 and any(v in s.lower().split()[:3] for v in strong_set):
            bullets.append(s)

    if not bullets:
        bullets = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+", line_preserved_text) if len(seg.strip().split()) >= 5]

    quantified_examples = [
        b[:160] for b in bullets
        if QUANTIFIED_RE.search(_VERSION_OR_DATE_RE.sub(" ", b))
    ]
    quantified_bullets_count = len(quantified_examples)
    unquantified_bullets_count = max(0, len(bullets) - quantified_bullets_count)

    words_lower = re.findall(r"\b[a-z]+\b", flat_text.casefold())
    strong_verbs = sorted({w for w in words_lower if w in strong_set})
    weak_phrases = sorted({p for p in weak_list if re.search(r"\b" + re.escape(p) + r"\b", flat_text.casefold())})

    word_counts = [len(b.split()) for b in bullets]
    avg_words = round(sum(word_counts) / max(1, len(word_counts)), 1)
    long_bullets = sum(1 for c in word_counts if c > int(imp_cfg["long_bullet_words_threshold"]))
    vague_short = sum(1 for c in word_counts if c < int(imp_cfg["short_bullet_words_threshold"]))
    optimal_bullets = sum(1 for c in word_counts if 10 <= c <= 32)

    impact_analysis = {
        "quantified_bullets_count": quantified_bullets_count,
        "quantified_examples": quantified_examples[:5],
        "weak_phrases_found": weak_phrases,
        "strong_action_verbs_found": strong_verbs,
        "bullet_quality": {
            "bullet_count": len(bullets),
            "optimal_bullets_count": optimal_bullets,
            "unquantified_bullets_count": unquantified_bullets_count,
            "average_bullet_words": avg_words,
            "long_bullets_count": long_bullets,
            "vague_short_bullets_count": vague_short,
        },
    }
    return impact_analysis, impact_analysis["bullet_quality"]


def compute_structure_rating(
    detected_sections: List[str],
    explicit_headers: List[str],
    section_texts: Dict[str, str],
    section_stats: Dict[str, Dict[str, int]],
    contact: Dict[str, Optional[str]],
    word_count: int,
    bullet_diagnostics: Dict[str, object],
    structure_rating_cfg: Dict[str, object],
) -> Dict[str, object]:
    """Compute the 100-point structure rating (Sections 40, Contact 15, Organisation 15, Length 15, Consistency 15)."""
    sr = structure_rating_cfg["structure_rating"]
    sec_w = sr["sections"]
    con_w = sr["contact"]
    org_w = sr["organisation"]
    len_w = sr["length"]
    cons_w = sr["consistency"]

    rules: List[Dict[str, object]] = []

    def _add_rule(rule: str, category: str, max_pts: float, earned: float, reason: str, fix: str = "") -> None:
        earned_r = _round2(min(max_pts, max(0.0, earned)))
        lost_r = _round2(max(0.0, max_pts - earned_r))
        rules.append({
            "rule": rule,
            "category": category,
            "max_points": max_pts,
            "earned": earned_r,
            "lost": lost_r,
            "reason": reason,
            "fix": fix,
        })

    # 1. Sections (40): Education 10, Skills 10, Experience or Projects 15, Summary 5
    edu_ok = "education" in detected_sections and section_stats.get("education", {}).get("word_count", 0) >= 2
    _add_rule(
        "Education section", "Sections", float(sec_w["education"]),
        float(sec_w["education"]) if edu_ok else (float(sec_w["education"]) * 0.5 if "education" in detected_sections else 0.0),
        "Education section present with content." if edu_ok else ("Education heading found with minimal content." if "education" in detected_sections else "Education section missing."),
        "Add a clearly labeled Education section with degree and dates.",
    )
    sk_ok = "skills" in detected_sections and section_stats.get("skills", {}).get("word_count", 0) >= 2
    _add_rule(
        "Skills section", "Sections", float(sec_w["skills"]),
        float(sec_w["skills"]) if sk_ok else (float(sec_w["skills"]) * 0.5 if "skills" in detected_sections else 0.0),
        "Skills section present with content." if sk_ok else ("Skills heading found with minimal content." if "skills" in detected_sections else "Skills section missing."),
        "Add a Skills section listing your core technical tools and languages.",
    )
    exp_ok = "experience" in detected_sections and section_stats.get("experience", {}).get("word_count", 0) >= 6
    proj_ok = "projects" in detected_sections and section_stats.get("projects", {}).get("word_count", 0) >= 6
    ep_ok = exp_ok or proj_ok
    ep_partial = ("experience" in detected_sections) or ("projects" in detected_sections)
    _add_rule(
        "Experience or Projects section", "Sections", float(sec_w["experience_or_projects"]),
        float(sec_w["experience_or_projects"]) if ep_ok else (float(sec_w["experience_or_projects"]) * 0.5 if ep_partial else 0.0),
        "Substantive Experience or Projects section present." if ep_ok else ("Experience/Projects stub found (<6 words)." if ep_partial else "Neither Experience nor Projects section found."),
        "Add an Experience or Projects section with bulleted technical work.",
    )
    sum_ok = "summary" in detected_sections and section_stats.get("summary", {}).get("word_count", 0) >= 4
    _add_rule(
        "Summary section", "Sections", float(sec_w["summary"]),
        float(sec_w["summary"]) if sum_ok else (float(sec_w["summary"]) * 0.5 if "summary" in detected_sections else 0.0),
        "Summary section present." if sum_ok else ("Summary heading found with minimal content." if "summary" in detected_sections else "Summary section missing."),
        "Add a concise 2-3 line Summary at the top of your resume.",
    )

    # 2. Contact (15): email 6, phone 5, LinkedIn or GitHub 4
    _add_rule(
        "Email address", "Contact", float(con_w["email"]),
        float(con_w["email"]) if contact.get("email") else 0.0,
        f"Email detected ({contact['email']})." if contact.get("email") else "No email address detected.",
        "Add a professional email address in the header.",
    )
    _add_rule(
        "Phone number", "Contact", float(con_w["phone"]),
        float(con_w["phone"]) if contact.get("phone") else 0.0,
        f"Phone detected ({contact['phone']})." if contact.get("phone") else "No phone number detected.",
        "Add a reachable phone number in the header.",
    )
    has_lg = bool(contact.get("linkedin") or contact.get("github"))
    _add_rule(
        "LinkedIn or GitHub", "Contact", float(con_w["linkedin_or_github"]),
        float(con_w["linkedin_or_github"]) if has_lg else 0.0,
        "LinkedIn and/or GitHub link detected." if has_lg else "Neither LinkedIn nor GitHub link detected.",
        "Add a LinkedIn or GitHub profile URL in the header.",
    )

    # 3. Organisation (15): clear headings 8, content and dates under correct heading 7
    clear_ratio = len(explicit_headers) / max(1, len(detected_sections)) if detected_sections else 0.0
    _add_rule(
        "Clear section headings", "Organisation", float(org_w["clear_headings"]),
        float(org_w["clear_headings"]) * clear_ratio,
        f"{len(explicit_headers)}/{max(1, len(detected_sections))} detected sections use standalone header lines.",
        "Place each section title (Summary, Experience, Projects, Skills, Education) on its own line.",
    )
    # Organisation content check (missing dates are penalized once in 'Dated education and job entries')
    date_re = re.compile(r"\b(?:19|20)\d{2}\b")
    exp_txt = section_texts.get("experience", "")
    edu_txt = section_texts.get("education", "")
    correct_checks = 0
    total_checks = 0
    for sec_name in ("experience", "education", "skills"):
        if sec_name in detected_sections:
            total_checks += 1
            if section_texts.get(sec_name, "").strip():
                correct_checks += 1
    org_content_ratio = (correct_checks / total_checks) if total_checks else 0.0
    _add_rule(
        "Content under correct heading", "Organisation", float(org_w["content_and_dates_under_correct_heading"]),
        float(org_w["content_and_dates_under_correct_heading"]) * org_content_ratio,
        f"{correct_checks}/{total_checks or 1} core sections contain properly placed content.",
        "Ensure each section has its content placed directly under its own heading.",
    )

    # 4. Length (15): 300-700 = 15; 200-299 or 701-900 = 8; else 0
    if int(len_w["ideal_min"]) <= word_count <= int(len_w["ideal_max"]):
        len_pts = float(len_w["ideal_points"])
        len_reason = f"Word count ({word_count}) is within the ideal 300-700 range."
    elif any(lo <= word_count <= hi for lo, hi in len_w["acceptable_ranges"]):
        len_pts = float(len_w["acceptable_points"])
        len_reason = f"Word count ({word_count}) is in the acceptable 200-299 or 701-900 range."
    else:
        len_pts = float(len_w["other_points"])
        len_reason = f"Word count ({word_count}) is outside 200-900 words."
    _add_rule(
        "Resume length", "Length", float(len_w["ideal_points"]),
        len_pts, len_reason,
        "Aim for 300-700 words by expanding sparse bullets or trimming filler.",
    )

    # 5. Consistency (15): share of bullets with 10-32 words * 8 + share of edu/job entries with dates * 7
    b_total = int(bullet_diagnostics.get("bullet_count", 0))
    b_opt = int(bullet_diagnostics.get("optimal_bullets_count", 0))
    b_share = (b_opt / b_total) if b_total > 0 else 0.0
    _add_rule(
        "Bullet length consistency (10-32 words)", "Consistency", float(cons_w["bullet_length_weight"]),
        float(cons_w["bullet_length_weight"]) * b_share,
        f"{b_opt}/{b_total} bullet(s) are 10-32 words.",
        "Keep bullets concise (10-32 words) instead of short one-liners or long blocks.",
    )
    entries_total = 0
    entries_dated = 0
    for txt in (exp_txt, edu_txt):
        if txt.strip():
            entries_total += 1
            if date_re.search(txt):
                entries_dated += 1
    d_share = (entries_dated / entries_total) if entries_total > 0 else 0.0
    _add_rule(
        "Dated education and job entries", "Consistency", float(cons_w["dated_entries_weight"]),
        float(cons_w["dated_entries_weight"]) * d_share,
        f"{entries_dated}/{entries_total or 1} experience/education blocks include dates.",
        "Include start and end dates (or 'Present') on every job and degree entry.",
    )

    total_score = _round2(sum(float(r["earned"]) for r in rules))
    rating = "Poor"
    for threshold, label in sr["rating_bands"]:
        if total_score >= float(threshold):
            rating = str(label)
            break

    top_three_fixes = [
        {
            "rule": r["rule"],
            "potential_points": r["lost"],
            "fix": r["fix"],
            "reason": r["reason"],
        }
        for r in sorted((x for x in rules if float(x["lost"]) > 0), key=lambda x: -float(x["lost"]))[:3]
    ]
    return {
        "structure_score": total_score,
        "structure_rating": rating,
        "rule_breakdown": rules,
        "top_three_fixes": top_three_fixes,
    }


def evaluate_evidence_consistency(
    weighted_keywords: List[Dict[str, object]],
    timeline_checks: Dict[str, object],
    section_texts: Dict[str, str],
) -> Tuple[Dict[str, object], float]:
    """Check cross-section corroboration and observable title/date/description consistency."""
    cross_validated = [
        k["keyword"]
        for k in weighted_keywords
        if "skills" in k["sections_found"] and ("experience" in k["sections_found"] or "projects" in k["sections_found"])
    ]
    uncorroborated = [
        k["keyword"]
        for k in weighted_keywords
        if k["sections_found"] == ["skills"] and k["category"] in {"hard_skill", "tool_framework"}
    ]
    observations: List[str] = []
    if uncorroborated:
        shown = ", ".join(uncorroborated[:6])
        extra = f" (+{len(uncorroborated) - 6} more)" if len(uncorroborated) > 6 else ""
        observations.append(
            f"Skills listed only in 'skills' without project/experience evidence: {shown}{extra}."
        )
    if timeline_checks.get("is_intern_or_trainee") and (timeline_checks.get("estimated_years_experience") or 0) >= 3.0:
        observations.append(
            "Title/summary mentions intern or trainee while observed work ranges total 3+ years (section: experience)."
        )
    if timeline_checks.get("formatting_issues"):
        observations.append(f"{timeline_checks['formatting_issues'][0]} (section: experience).")
    if section_texts.get("experience") and not weighted_keywords:
        observations.append("Experience section present but no configured technical skills were matched (section: experience).")

    total_tech = len(cross_validated) + len(uncorroborated)
    if total_tech > 0:
        corroboration_ratio = len(cross_validated) / total_tech
        base_score = 45.0 + corroboration_ratio * 55.0
    elif any("experience" in k["sections_found"] or "projects" in k["sections_found"] for k in weighted_keywords):
        base_score = 74.0
    else:
        base_score = 42.0

    deduction = min(20.0, len(timeline_checks.get("formatting_issues", [])) * 8.0)
    score = _round2(max(0.0, min(100.0, base_score - deduction)))
    return {
        "cross_validated_skills": cross_validated,
        "uncorroborated_skills": uncorroborated,
        "observations": observations,
    }, score


def evaluate_job_description(
    flat_resume: str,
    job_description: str,
    taxonomy: Optional[DomainTaxonomy] = None,
    custom_weights: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, object], float]:
    """Compare resume evidence against supplied job description (required vs preferred)."""
    tax = taxonomy or get_default_domain_taxonomy()
    jd_clean = re.sub(r"\s+", " ", job_description).strip()
    masked_jd = re.sub(r"https?://\S+|\S+@\S+", " ", jd_clean, flags=re.I)

    jd_terms: List[Tuple[str, str, float, int]] = []
    seen = set()
    for term in tax.all_skills:
        cnt = count_term(masked_jd, term)
        if cnt == 0:
            for alias in tax.aliases.get(term.casefold(), []):
                cnt += count_term(masked_jd, alias)
        if cnt == 0:
            continue
        key = norm_token(term)
        if key in seen:
            continue
        seen.add(key)

        prefix = r"(?<!\w)" if term.startswith(".") else r"(?<![\w.])"
        masked_jd = re.sub(prefix + re.escape(term) + r"(?!\w)", " ", masked_jd, flags=re.I)

        pos = jd_clean.casefold().find(term.casefold())
        ctx = jd_clean[max(0, pos - 70):pos + len(term) + 40] if pos >= 0 else ""
        tier = "preferred" if _PREFERRED_RE.search(ctx) and not _REQUIRED_RE.search(ctx) else "required"
        weight = 1.5 if tier == "required" else 0.85
        if custom_weights:
            for cw_k, cw_v in custom_weights.items():
                if norm_token(cw_k) == key:
                    weight = max(0.0, float(cw_v))
                    break
        jd_terms.append((term, tier, weight, cnt))

    # Also capture unfamiliar specialized technical terms from the JD (e.g. ROS2, IsaacSim)
    for cand in re.findall(r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{1,4}[0-9]+[A-Za-z0-9]*)\b", masked_jd):
        key = norm_token(cand)
        if key in seen or len(cand) < 3:
            continue
        seen.add(key)
        jd_terms.append((cand, "required", 1.25, count_term(jd_clean, cand)))

    total_w = sum(w for _, _, w, _ in jd_terms) or 1.0
    matched_w = 0.0
    required_matched: List[str] = []
    preferred_matched: List[str] = []
    missing_reqs: List[Dict[str, object]] = []

    from .config_loader import get_default_interests_relevance_config
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    stack_cfg = get_default_interests_relevance_config().get("stack_expansions", {})
    direct_stack_triggers: Dict[str, List[str]] = {}
    inferred_stack_triggers: Dict[str, List[str]] = {}
    for stack_name, s_data in stack_cfg.items():
        all_names = [stack_name] + list(s_data.get("aliases", []))
        for comp in s_data.get("direct_components", []):
            direct_stack_triggers.setdefault(norm_token(comp), []).extend(all_names)
        for comp in s_data.get("inferred_components", []):
            inferred_stack_triggers.setdefault(norm_token(comp), []).extend(all_names)

    for term, tier, weight, jd_cnt in jd_terms:
        exact_cnt = count_term(flat_resume, term)
        alias_cnt = 0
        if exact_cnt == 0:
            for alias in tax.aliases.get(term.casefold(), []):
                alias_cnt += count_term(flat_resume, alias)
        t_norm = norm_token(term)
        stack_direct = any(count_term(flat_resume, sn) > 0 for sn in direct_stack_triggers.get(t_norm, []))
        stack_inferred = any(count_term(flat_resume, sn) > 0 for sn in inferred_stack_triggers.get(t_norm, []))

        if exact_cnt > 0 or alias_cnt > 0 or stack_direct:
            matched_w += weight
            if tier == "required":
                required_matched.append(term)
            else:
                preferred_matched.append(term)
        elif stack_inferred:
            matched_w += weight * 0.5
            if tier == "required":
                required_matched.append(term)
            else:
                preferred_matched.append(term)
        else:
            missing_reqs.append({
                "keyword": term,
                "tier": tier,
                "weight": round(weight, 2),
                "jd_count": jd_cnt,
                "potential_gain": _round2((weight / total_w) * 100.0),
            })

    missing_reqs.sort(key=lambda x: (-float(x["potential_gain"]), x["keyword"]))
    req_match_pct = (matched_w / total_w) * 100.0 if jd_terms else 0.0
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        mat = vec.fit_transform([flat_resume, jd_clean])
        sem_sim = float(cosine_similarity(mat[0:1], mat[1:2])[0][0]) * 100.0
    except Exception:
        sem_sim = req_match_pct

    jd_match_score = _round2(0.85 * req_match_pct + 0.15 * sem_sim) if jd_terms else _round2(sem_sim)
    return {
        "total_jd_terms": len(jd_terms),
        "required_matched": required_matched,
        "preferred_matched": preferred_matched,
        "missing_requirements": missing_reqs,
        "semantic_similarity": _round2(sem_sim),
        "jd_match_score": jd_match_score,
    }, jd_match_score


def compute_seven_axis_ledger(
    mode: str,
    scoring_cfg: ScoringConfig,
    skill_depth_score: float,
    weighted_keywords: List[Dict[str, object]],
    stuffed_keywords: List[str],
    impact_analysis: Dict[str, object],
    bullet_diagnostics: Dict[str, object],
    consistency_data: Dict[str, object],
    consistency_score: float,
    detected_sections: List[str],
    section_stats: Dict[str, Dict[str, int]],
    structure_score_override: Optional[float],
    structure_rating_label: str,
    structure_rule_breakdown: List[Dict[str, object]],
    timeline_checks: Dict[str, object],
    ocr_issues: List[str],
    word_count: int,
    contact: Dict[str, Optional[str]],
    likely_role: Optional[str],
    role_confidence: float,
    job_alignment_score: Optional[float],
) -> Tuple[Dict[str, Dict[str, object]], float]:
    """Compute all 7 dimension scores and reconcile overall_score via Decimal arithmetic."""
    st_cfg = scoring_cfg.structure_weights
    imp_cfg = scoring_cfg.impact_weights
    rd_cfg = scoring_cfg.readability_weights

    # 2. impact_execution (requires quantified volume, ratio, outcome diversity, and strong verbs)
    q_count = int(impact_analysis["quantified_bullets_count"])
    q_examples = " ".join(str(x) for x in impact_analysis.get("quantified_examples", []))
    outcome_cats = sum(
        1 for pat in (
            r"%|percent",
            r"\b(?:ms|s|sec|seconds?|min|minutes?|hrs?|hours?)\b",
            r"\b(?:users?|clients?|requests?|reqs?|rps|qps|records?|queries?|items?)\b",
            r"(?:₹|\$|€|£|\bcost|\brevenue|\bsavings?)",
            r"\b(?:test\s+cases?|bugs?|defects?|coverage|f1|auc|accuracy)\b",
        )
        if re.search(pat, q_examples, re.I)
    )
    total_b = int(bullet_diagnostics.get("bullet_count", 0))
    strong_count = len(impact_analysis["strong_action_verbs_found"])
    weak_count = len(impact_analysis["weak_phrases_found"])
    avg_b_words = float(bullet_diagnostics["average_bullet_words"])
    clarity_pts = (
        float(imp_cfg["optimal_clarity_points"])
        if float(imp_cfg["optimal_bullet_words_min"]) <= avg_b_words <= float(imp_cfg["optimal_bullet_words_max"])
        else (float(imp_cfg["fallback_clarity_points"]) if total_b > 0 and avg_b_words >= 6.0 else 0.0)
    )
    q_count_pts = min(35.0, q_count * 8.75)
    q_ratio_pts = 15.0 * (q_count / max(1, total_b)) if q_count > 0 else 0.0
    q_div_pts = min(10.0, outcome_cats * 5.0)
    verb_pts = min(30.0, strong_count * 5.0)
    impact_raw = (
        q_count_pts
        + q_ratio_pts
        + q_div_pts
        + verb_pts
        + clarity_pts
        - min(float(imp_cfg["weak_phrase_penalty_cap"]), weak_count * float(imp_cfg["penalty_per_weak_phrase"]))
    )
    if impact_raw > 78.0:
        impact_raw = 78.0 + (impact_raw - 78.0) * 0.72
    impact_score = _round2(max(0.0, min(100.0, impact_raw)))

    # 4. structure_timeline (uses the unified 100-point structure rating)
    core_sections = list(st_cfg["core_sections"])
    present_core = sum(1 for s in core_sections if s in detected_sections)
    structure_score = _round2(structure_score_override if structure_score_override is not None else 0.0)
    structure_deductions = [
        f"-{r['lost']:.2f} pts ({r['rule']}): {r['reason']}"
        for r in structure_rule_breakdown
        if float(r["lost"]) > 0
    ]

    # 5. ocr_hygiene
    length_penalty = (
        float(rd_cfg["short_resume_penalty"])
        if word_count < int(rd_cfg["min_word_count"])
        else (float(rd_cfg["long_resume_penalty"]) if word_count > int(rd_cfg["max_word_count"]) else 0.0)
    )
    ocr_penalty = min(float(rd_cfg["ocr_penalty_cap"]), len(ocr_issues) * float(rd_cfg["penalty_per_ocr_issue"]))
    ocr_score = _round2(max(0.0, 100.0 - ocr_penalty - length_penalty))

    # 6. contact_completeness (required: email, phone = 35 each; optional: linkedin, github, portfolio, location = 7.5 each)
    req_fields = list(st_cfg.get("required_contact_fields", ["email", "phone"]))
    opt_fields = list(st_cfg.get("optional_contact_fields", ["linkedin", "github", "portfolio", "location"]))
    req_pts = sum(float(st_cfg.get("contact_points_per_required", 35.0)) for f in req_fields if contact.get(f))
    opt_pts = sum(float(st_cfg.get("contact_points_per_optional", 7.5)) for f in opt_fields if contact.get(f))
    contact_score = _round2(min(100.0, req_pts + opt_pts))

    # 7. role_alignment ('not scored' in resume_only; scored in job_description mode)
    if mode == "job_description" and job_alignment_score is not None:
        role_score: Optional[float] = _round2(job_alignment_score)
        role_evidence = [f"JD requirement alignment score={role_score}"]
        role_deductions = [f"-{round(100.0 - role_score, 2)} pts: unmatched JD requirements"] if role_score < 100.0 else []
    else:
        role_score = None
        role_evidence = [
            f"Not scored in resume_only mode (inferred '{likely_role}', confidence={role_confidence})"
            if likely_role
            else "Not scored in resume_only mode"
        ]
        role_deductions = []

    # Fresher with zero experience and zero projects: mark impact_execution as 'not scored' rather than 0
    has_work_or_proj = bool("experience" in detected_sections or "projects" in detected_sections)
    final_impact_score: Optional[float] = impact_score if (has_work_or_proj or bullet_diagnostics["bullet_count"] > 0) else None

    # Build explicit point-deduction explanations for every dimension
    skill_deductions: List[str] = []
    if stuffed_keywords:
        skill_deductions.append(f"-{min(15.0, len(stuffed_keywords) * 5.0):.2f} pts: keyword stuffing on {', '.join(stuffed_keywords)}")
    if skill_depth_score < 100.0:
        skill_deductions.append(f"{skill_depth_score - 100.0:.2f} pts below 100 benchmark: fewer/less cross-validated skills than 34.0-pt target")

    impact_deductions: List[str] = []
    if q_count < 4:
        missing_q_pts = min(50.0, 4 * 12.5) - min(50.0, q_count * 12.5)
        impact_deductions.append(f"-{missing_q_pts:.2f} pts: {q_count}/4 quantified bullets")
    if strong_count < 7:
        missing_v_pts = min(35.0, 7 * 5.0) - min(35.0, strong_count * 5.0)
        impact_deductions.append(f"-{missing_v_pts:.2f} pts: {strong_count}/7 strong action verbs")
    if clarity_pts < 15.0:
        impact_deductions.append(f"-{15.0 - clarity_pts:.2f} pts: bullet length outside 10-32 word optimal range")
    if weak_count > 0:
        impact_deductions.append(f"-{min(20.0, weak_count * 6.0):.2f} pts: {weak_count} weak phrase(s)")

    consistency_deductions = list(consistency_data["observations"])
    if consistency_score < 100.0 and not consistency_deductions:
        consistency_deductions.append(f"{consistency_score - 100.0:.2f} pts: partial skill corroboration")

    structure_deductions_final = structure_deductions

    ocr_deductions: List[str] = []
    if ocr_issues:
        ocr_deductions.append(f"-{ocr_penalty:.2f} pts: {len(ocr_issues)} OCR/hygiene issue(s)")
    if length_penalty:
        ocr_deductions.append(f"-{length_penalty:.2f} pts: word count ({word_count}) outside 120-1200 optimal range")

    contact_deductions: List[str] = []
    for f in req_fields:
        if not contact.get(f):
            contact_deductions.append(f"-{float(st_cfg.get('contact_points_per_required', 50.0)):.2f} pts: missing required '{f}'")
    opt_pen = float(st_cfg.get("contact_points_per_optional", 0.0))
    if opt_pen > 0:
        for f in opt_fields:
            if not contact.get(f):
                contact_deductions.append(f"-{opt_pen:.2f} pts: optional '{f}' not found")

    dim_scores = {
        "skill_depth": (skill_depth_score, [f"{len(weighted_keywords)} configured skills matched"], skill_deductions),
        "impact_execution": (
            final_impact_score,
            [f"{q_count} quantified bullet(s), {strong_count} strong verb(s)"] if final_impact_score is not None else ["Not scored: no experience or project bullets found"],
            impact_deductions if final_impact_score is not None else [],
        ),
        "evidence_consistency": (
            consistency_score,
            [
                f"{len(consistency_data['cross_validated_skills'])} cross-validated skill(s)",
                f"AI semantic coherence={consistency_data.get('ai_semantic_coherence', 0)}%",
            ],
            consistency_deductions,
        ),
        "structure_timeline": (structure_score, [f"Rating={structure_rating_label}, {present_core}/{len(core_sections)} core sections"], structure_deductions_final),
        "ocr_hygiene": (ocr_score, [f"{word_count} cleaned words, {len(ocr_issues)} OCR issue(s)"], ocr_deductions),
        "contact_completeness": (contact_score, [f"Detected: {', '.join(k for k in req_fields + opt_fields if contact.get(k)) or 'none'}"], contact_deductions),
        "role_alignment": (role_score, role_evidence, role_deductions),
    }

    mode_w = scoring_cfg.mode_weights.get(mode, {})
    criteria_map = scoring_cfg.dimension_criteria
    ledger: Dict[str, Dict[str, object]] = {}

    # Rescale weights across scored dimensions so active weights sum to 1.00
    raw_weights = {dim: Decimal(str(mode_w.get(dim, "0.00"))) for dim in dim_scores}
    active_weight_sum = sum(raw_weights[d] for d, (sc, _, _) in dim_scores.items() if sc is not None)
    if active_weight_sum <= Decimal("0"):
        active_weight_sum = Decimal("1.00")

    total_exact_dec = Decimal("0")
    for dim, (sc, ev, ded) in dim_scores.items():
        if sc is None:
            ledger[dim] = {
                "dimension_name": dim,
                "score": None,
                "weight": 0.0,
                "weighted_points": 0.0,
                "evidence_used": ev,
                "rule_or_criterion": criteria_map.get(dim, dim),
                "deductions_or_bonuses": ded,
                "confidence_or_status": "not scored",
            }
            continue
        w_rescaled = raw_weights[dim] / active_weight_sum
        sc_dec = Decimal(str(sc))
        exact_wp = sc_dec * w_rescaled
        total_exact_dec += exact_wp
        ledger[dim] = {
            "dimension_name": dim,
            "score": float(sc_dec),
            "weight": float(w_rescaled.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)),
            "weighted_points": float(exact_wp.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
            "evidence_used": ev,
            "rule_or_criterion": criteria_map.get(dim, dim),
            "deductions_or_bonuses": ded,
            "confidence_or_status": "evaluated",
        }

    overall_score = float(total_exact_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return ledger, overall_score
