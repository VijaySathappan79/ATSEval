"""Evidence-Based Relevance Analysis with WorkUnit Grouping & Single Evidence Map."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .config_loader import get_default_interests_relevance_config
from .entities import count_term, norm_token

_EXPLICIT_INTRO_RE = re.compile(
    r"\b(?:interested\s+in|interest\s+in|areas?\s+of\s+interest(?:\s+include)?|passionate\s+about)\s+([^.!?\n]+)",
    re.I,
)
_BULLET_PREFIX_RE = re.compile(r"^[•▪●·\-*]\s+")


def _normalize_variants(text: str, plural_variants: Dict[str, str]) -> str:
    normed = text
    for variant, canonical in plural_variants.items():
        normed = re.sub(r"(?<!\w)" + re.escape(variant) + r"(?!\w)", canonical, normed, flags=re.I)
    return normed


_DATE_ONLY_RE = re.compile(
    r"^(?:(?:[A-Za-zÀ-ÖØ-öø-ÿ]{3,}\.?\s+)?(?:19|20)\d{2})\s*(?:-|–|—|to|bis|au|a)\s*(?:(?:[A-Za-zÀ-ÖØ-öø-ÿ]{3,}\.?\s+)?(?:19|20)\d{2}|Present|Current|Now)$",
    re.I,
)
_TECH_LIST_LINE_RE = re.compile(r"^(?:Tech(?:nology)?\s*Stack|Technologies|Tools|Environment)\s*:", re.I)


def _parse_work_units(section_text: str, section_name: str) -> List[Dict[str, Any]]:
    """Group each job or project title with all its dates, tech lines, and bullets into one WorkUnit."""
    if not section_text.strip():
        return []
    lines = [ln.strip() for ln in section_text.splitlines() if ln.strip()]
    units: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None

    for ln in lines:
        is_bullet = bool(_BULLET_PREFIX_RE.match(ln))
        clean_ln = _BULLET_PREFIX_RE.sub("", ln).strip()
        if not clean_ln:
            continue
        is_metadata_or_fragment = bool(
            _DATE_ONLY_RE.match(clean_ln)
            or _TECH_LIST_LINE_RE.match(clean_ln)
            or clean_ln[0].islower()
        )
        if not is_bullet and not is_metadata_or_fragment:
            if current is not None:
                current["full_text"] = " ".join([current["title"]] + current["bullets"]).strip()
                units.append(current)
            current = {
                "unit_id": f"{section_name}_{len(units) + 1}",
                "section": section_name,
                "title": clean_ln,
                "bullets": [],
                "full_text": clean_ln,
            }
        elif _DATE_ONLY_RE.match(clean_ln) and current is not None and not is_bullet:
            current["title"] = f"{current['title']} ({clean_ln})"
        else:
            if current is None:
                current = {
                    "unit_id": f"{section_name}_{len(units) + 1}",
                    "section": section_name,
                    "title": f"{section_name.title()} Entry {len(units) + 1}",
                    "bullets": [],
                    "full_text": "",
                }
            current["bullets"].append(clean_ln)

    if current is not None:
        current["full_text"] = " ".join([current["title"]] + current["bullets"]).strip()
        units.append(current)
    return units


def _extract_headline(line_preserved_text: str, section_vocab: Dict[str, Any]) -> str:
    header_res = []
    for vocab in section_vocab.values():
        alts = "|".join(re.escape(t) for t in vocab["header_terms"])
        header_res.append(re.compile(rf"^(?:{alts})\b[:\-]*$", re.I))

    headline_lines: List[str] = []
    for ln in line_preserved_text.splitlines()[:8]:
        s = ln.strip()
        if not s:
            continue
        if any(pat.match(s) for pat in header_res):
            break
        headline_lines.append(s)
    return " ".join(headline_lines)


def _extract_stated_interests(
    interest_sources: Dict[str, str],
    areas_cfg: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Extract stated interests from Interests section and explicit introducer clauses only."""
    # Sort all (phrase, area_name, is_exact) longest-first so 'distributed systems' masks 'systems'
    phrase_candidates: List[Tuple[str, str, str]] = []
    for area_name, area_data in areas_cfg.items():
        phrase_candidates.append((area_name, area_name, "exact"))
        for alias in area_data.get("header_aliases", []):
            phrase_candidates.append((alias, area_name, "configured_alias"))
    phrase_candidates.sort(key=lambda x: len(x[0]), reverse=True)

    clauses: List[Tuple[str, str, str]] = []
    for src_name, src_txt in interest_sources.items():
        if not src_txt.strip():
            continue
        if src_name == "interests":
            clauses.append((src_name, src_txt, "explicit"))
        else:
            for m in _EXPLICIT_INTRO_RE.finditer(src_txt):
                clauses.append((src_name, m.group(1).strip(), "explicit"))

    mapped: List[Dict[str, Any]] = []
    seen_areas: Set[str] = set()
    unmapped: List[str] = []

    for src_name, clause_txt, src_type in clauses:
        masked_clause = clause_txt
        for phrase, area_name, method in phrase_candidates:
            if count_term(masked_clause, phrase) > 0:
                if area_name not in seen_areas:
                    seen_areas.add(area_name)
                    mapped.append({
                        "interest": phrase,
                        "canonical_area": area_name,
                        "source_type": src_type,
                        "source_section": src_name,
                        "match_method": method,
                        "related_skills": areas_cfg[area_name].get("related_skills", []),
                        "related_tasks": areas_cfg[area_name].get("related_tasks", []),
                    })
                masked_clause = re.sub(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", " ", masked_clause, flags=re.I)

        # Check remaining comma/and-separated fragments in Interests section for unmapped interests
        if src_name == "interests":
            for frag in re.split(r"[,;/]|\band\b", masked_clause, flags=re.I):
                clean_frag = frag.strip(" .:-")
                if len(clean_frag) >= 3 and len(clean_frag.split()) <= 4:
                    unmapped.append(clean_frag)

    return mapped, unmapped


def compute_relevance(
    line_preserved_text: str,
    section_texts: Dict[str, str],
    weighted_keywords: List[Dict[str, object]],
    section_vocab: Dict[str, Any],
    quantified_re: re.Pattern,
    relevance_cfg: Optional[Dict[str, Any]] = None,
    line_preserved_sections: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Build a single evidence_map (interest -> skill -> unit -> bullets) and derive all outputs from it."""
    cfg = relevance_cfg or get_default_interests_relevance_config()
    sc_cfg = cfg["scoring"]
    areas_cfg = cfg["areas_of_interest"]
    implied_map: Dict[str, List[str]] = cfg.get("implied_skills", {})
    plural_variants: Dict[str, str] = cfg.get("plural_variants", {})
    core_norm = {norm_token(s) for s in cfg.get("core_skills", [])}
    excluded_tools = {norm_token(s) for s in sc_cfg.get("excluded_general_tools", [])}

    # Build reverse implication map & stack_expansions map from config
    reverse_implied: Dict[str, List[str]] = {}
    for trigger, targets in implied_map.items():
        for tgt in targets:
            reverse_implied.setdefault(norm_token(tgt), []).append(trigger)

    stack_direct_triggers: Dict[str, List[str]] = {}
    stack_inferred_triggers: Dict[str, List[str]] = {}
    for stack_name, s_data in cfg.get("stack_expansions", {}).items():
        stack_triggers = [stack_name] + list(s_data.get("aliases", []))
        for comp in s_data.get("direct_components", []):
            stack_direct_triggers.setdefault(norm_token(comp), []).extend(stack_triggers)
        for comp in s_data.get("inferred_components", []):
            stack_inferred_triggers.setdefault(norm_token(comp), []).extend(stack_triggers)

    # Parse jobs and projects as WorkUnits (title + all bullets)
    lp_secs = line_preserved_sections or section_texts
    proj_units = _parse_work_units(lp_secs.get("projects", ""), "projects")
    exp_units = _parse_work_units(lp_secs.get("experience", ""), "experience")
    all_units = proj_units + exp_units

    # Determine Direct vs Inferred support for every configured skill + stack-expanded components across WorkUnits
    listed_skills = sorted({str(kw["keyword"]) for kw in weighted_keywords if "skills" in kw["sections_found"]})
    direct_skills: Set[str] = set()
    inferred_skills: Set[str] = set()
    skill_unit_links: Dict[str, List[Dict[str, Any]]] = {}

    candidate_skill_names = sorted({str(kw["keyword"]) for kw in weighted_keywords} | {
        comp
        for s_data in cfg.get("stack_expansions", {}).values()
        for comp in (list(s_data.get("direct_components", [])) + list(s_data.get("inferred_components", [])))
    })

    for k_name in candidate_skill_names:
        k_norm = norm_token(k_name)
        k_var = _normalize_variants(k_name, plural_variants)
        triggers = reverse_implied.get(k_norm, [])
        d_stack_trigs = stack_direct_triggers.get(k_norm, [])
        i_stack_trigs = stack_inferred_triggers.get(k_norm, [])
        for unit in all_units:
            u_norm_text = _normalize_variants(unit["full_text"], plural_variants)
            has_direct = (
                count_term(unit["full_text"], k_name) > 0
                or count_term(u_norm_text, k_var) > 0
                or any(count_term(u_norm_text, st) > 0 for st in d_stack_trigs)
            )
            if has_direct:
                direct_skills.add(k_name)
                supp_bullets = [
                    b for b in unit["bullets"]
                    if count_term(b, k_name) > 0
                    or count_term(_normalize_variants(b, plural_variants), k_var) > 0
                    or any(count_term(_normalize_variants(b, plural_variants), st) > 0 for st in d_stack_trigs)
                ]
                skill_unit_links.setdefault(k_name, []).append({
                    "unit_id": unit["unit_id"],
                    "section": unit["section"],
                    "title": unit["title"],
                    "bullets": supp_bullets or ([unit["title"]] if not unit["bullets"] else []),
                    "link_type": "Direct",
                })
            elif any(count_term(u_norm_text, trig) > 0 for trig in triggers + i_stack_trigs):
                inferred_skills.add(k_name)
                matched_trigs = [t for t in triggers + i_stack_trigs if count_term(u_norm_text, t) > 0]
                supp_bullets = [
                    b for b in unit["bullets"]
                    if any(count_term(_normalize_variants(b, plural_variants), t) > 0 for t in matched_trigs)
                ]
                skill_unit_links.setdefault(k_name, []).append({
                    "unit_id": unit["unit_id"],
                    "section": unit["section"],
                    "title": unit["title"],
                    "bullets": supp_bullets or ([unit["title"]] if not unit["bullets"] else []),
                    "link_type": "Inferred",
                })

    demonstrated_skills = sorted(direct_skills | inferred_skills)
    # Guarantee no skill is both supported and unsupported
    tech_skills = [
        kw for kw in weighted_keywords
        if kw["category"] in {"hard_skill", "tool_framework"}
        and norm_token(str(kw["keyword"])) not in excluded_tools
    ]
    total_skill_w = 0.0
    used_skill_w = 0.0
    skills_with_no_evidence: List[str] = []

    for kw in tech_skills:
        k_name = str(kw["keyword"])
        w = float(sc_cfg["core_skill_weight"]) if norm_token(k_name) in core_norm else float(sc_cfg["standard_skill_weight"])
        total_skill_w += w
        if k_name in direct_skills:
            used_skill_w += w
        elif k_name in inferred_skills:
            used_skill_w += w * 0.5  # Inferred gets half credit
        else:
            skills_with_no_evidence.append(k_name)

    skills_used_ratio = (used_skill_w / total_skill_w) if total_skill_w > 0 else 0.0

    # Extract stated interests (also check implicit summary lines if summary heading is missing)
    headline_txt = _extract_headline(line_preserved_text, section_vocab)
    interest_sources = {
        "interests": section_texts.get("interests", ""),
        "summary": section_texts.get("summary", "") or headline_txt,
        "headline": headline_txt,
    }
    stated_interests, unmapped_interests = _extract_stated_interests(interest_sources, areas_cfg)

    # Abstain when no interests are stated
    if not stated_interests and not unmapped_interests:
        score_10 = round(skills_used_ratio * 10.0, 1)
        fixes = []
        if skills_with_no_evidence:
            fixes.append(f"If genuinely used, add project or experience examples demonstrating: {', '.join(skills_with_no_evidence)}.")
        return {
            "interests_stated": False,
            "status": "not_stated",
            "note": "No areas of interest explicitly stated; scored on skill usage scaled to 10.",
            "relevance_score_out_of_10": score_10,
            "evidence_consistency_score": round(skills_used_ratio * 100.0, 2),
            "stated_interests": [],
            "listed_skills": listed_skills,
            "demonstrated_skills": demonstrated_skills,
            "evidence_map": [],
            "breakdown": {"interests_backed_points": 0.0, "skills_used_points": score_10, "work_fits_points": 0.0},
            "interest_details": [],
            "skills_with_no_evidence": skills_with_no_evidence,
            "unlinked_projects": [u["title"] for u in proj_units],
            "top_three_fixes": fixes[:3],
        }

    # Build the SINGLE evidence_map: interest -> skill -> unit -> supporting bullets
    evidence_map: List[Dict[str, Any]] = []
    interest_details: List[Dict[str, Any]] = []
    backed_scores: List[float] = []
    linked_unit_ids: Set[str] = set()

    for item in stated_interests:
        rel_skills = item["related_skills"]
        rel_tasks = item["related_tasks"]
        rel_skill_norms = {norm_token(s) for s in rel_skills}

        matched_skills: List[str] = []
        unit_evidences: Dict[str, Dict[str, Any]] = {}
        link_types_seen: Set[str] = set()

        # 1. Skill-based links
        for k_name, links in skill_unit_links.items():
            if norm_token(k_name) in rel_skill_norms:
                matched_skills.append(k_name)
                for lnk in links:
                    link_types_seen.add(lnk["link_type"])
                    linked_unit_ids.add(lnk["unit_id"])
                    u_entry = unit_evidences.setdefault(lnk["unit_id"], {
                        "unit_id": lnk["unit_id"],
                        "section": lnk["section"],
                        "title": lnk["title"],
                        "bullets": [],
                        "link_types": set(),
                    })
                    u_entry["bullets"].extend(lnk["bullets"])
                    u_entry["link_types"].add(lnk["link_type"])

        # 2. Task/method links (supporting concept skills & reliability/ML tasks per WorkUnit)
        matched_tasks: Set[str] = set()
        for unit in all_units:
            u_norm = _normalize_variants(unit["full_text"], plural_variants)
            unit_tasks = [t for t in rel_tasks if count_term(u_norm, t) > 0]
            if unit_tasks:
                matched_tasks.update(unit_tasks)
                linked_unit_ids.add(unit["unit_id"])
                u_entry = unit_evidences.setdefault(unit["unit_id"], {
                    "unit_id": unit["unit_id"],
                    "section": unit["section"],
                    "title": unit["title"],
                    "bullets": [],
                    "link_types": set(),
                })
                task_bullets = [
                    b for b in unit["bullets"]
                    if any(count_term(_normalize_variants(b, plural_variants), t) > 0 for t in unit_tasks)
                ]
                u_entry["bullets"].extend(task_bullets or ([unit["title"]] if not unit["bullets"] else []))
                u_entry["link_types"].add("Direct" if matched_skills else "Inferred")

        supp_projects = [v["title"] for v in unit_evidences.values() if v["section"] == "projects"]
        supp_experience = [v["title"] for v in unit_evidences.values() if v["section"] == "experience"]
        all_bullets = [b for v in unit_evidences.values() for b in v["bullets"]]
        supp_outcomes = sorted({b[:140] for b in all_bullets if quantified_re.search(b)})

        # Compute signal count (Direct=1.0, Inferred=0.5, tasks up to 2)
        skill_credit = sum(1.0 if s in direct_skills else 0.5 for s in set(matched_skills))
        task_credit = min(2.0, float(len(matched_tasks)))
        total_signals = skill_credit + (task_credit if unit_evidences else 0.0)

        if total_signals >= 2.0 and unit_evidences:
            backed_pts = float(sc_cfg["interests_backed_max"])
            status = "Strong"
            rel_100 = 100.0 if (supp_projects and supp_experience and supp_outcomes) else (90.0 if (supp_projects and supp_experience) else 80.0)
        elif total_signals >= 1.0 and unit_evidences:
            backed_pts = float(sc_cfg["interests_backed_max"]) * 0.5
            status = "Partial"
            rel_100 = 50.0
        else:
            backed_pts = 0.0
            status = "None"
            rel_100 = 0.0

        backed_scores.append(backed_pts)
        overall_link_type = "Direct" if "Direct" in link_types_seen else ("Inferred" if unit_evidences else "None")

        gaps: List[str] = []
        if status == "None":
            gaps.append(f"Interest stated ('{item['interest']}'); supporting evidence not found in projects or experience.")
        elif not supp_outcomes:
            gaps.append(f"If available, add a verified measurable outcome to a '{item['interest']}' project or role bullet.")

        ev_spans = [
            {
                "section": v["section"],
                "span": f"{v['title']}: {v['bullets'][0][:100]}" if v["bullets"] else v["title"],
                "relationship": f"{v['section']}_evidence",
                "match_method": "Direct" if "Direct" in v["link_types"] else "Inferred",
            }
            for v in unit_evidences.values()
        ]
        ev_sections = sorted({v["section"] for v in unit_evidences.values()})

        detail = {
            "interest": item["interest"],
            "canonical_area": item["canonical_area"],
            "source_type": item["source_type"],
            "source_section": item["source_section"],
            "relevance_score": rel_100,
            "status": status,
            "link_type": overall_link_type,
            "supporting_skills": sorted(set(matched_skills)),
            "supporting_projects": supp_projects,
            "supporting_experience": supp_experience,
            "supporting_outcomes": supp_outcomes,
            "evidence_sections": ev_sections,
            "evidence_spans": ev_spans,
            "match_method": item["match_method"],
            "confidence": 0.90 if status == "Strong" else (0.65 if status == "Partial" else 0.25),
            "gaps": gaps,
        }
        interest_details.append(detail)
        evidence_map.append({
            "interest": item["interest"],
            "skills": detail["supporting_skills"],
            "units": [
                {**v, "link_types": sorted(v["link_types"])}
                for v in unit_evidences.values()
            ],
            "link_type": overall_link_type,
            "status": status,
        })

    # Add unmapped interests as "Not mapped" and exclude from score
    for um in unmapped_interests:
        interest_details.append({
            "interest": um,
            "canonical_area": "Not mapped",
            "source_type": "explicit",
            "source_section": "interests",
            "relevance_score": 0.0,
            "status": "Not mapped",
            "link_type": "None",
            "supporting_skills": [],
            "supporting_projects": [],
            "supporting_experience": [],
            "supporting_outcomes": [],
            "evidence_sections": [],
            "evidence_spans": [],
            "match_method": "unmapped",
            "confidence": 0.0,
            "gaps": [f"'{um}' has no mapping in interests_relevance config; excluded from score."],
        })

    interests_backed_pts = (sum(backed_scores) / len(backed_scores)) if backed_scores else 0.0
    skills_used_pts = skills_used_ratio * float(sc_cfg["skills_used_max"])

    # Calculate "Work that fits" per job or project WorkUnit (not per bullet)
    total_units = len(all_units)
    work_fits_pts = ((len(linked_unit_ids) / total_units) * float(sc_cfg["work_fits_max"])) if total_units > 0 else 0.0

    score_10 = round(min(10.0, interests_backed_pts + skills_used_pts + work_fits_pts), 1)
    unlinked_projects = [u["title"] for u in proj_units if u["unit_id"] not in linked_unit_ids]

    fixes: List[str] = []
    for d in interest_details:
        if d["status"] == "None":
            fixes.append(f"The resume does not yet show supporting project or work evidence for '{d['interest']}'. As a future option, if you complete a relevant project, add it with measurable outcomes.")
    if skills_with_no_evidence:
        fixes.append(f"Listed skills without project/experience evidence ({', '.join(skills_with_no_evidence)}): if genuinely used, add a bullet describing how each was applied.")
    if unlinked_projects:
        fixes.append("Clarify how your unlinked project(s) connect to your stated areas of interest, if applicable.")

    return {
        "interests_stated": True,
        "status": "evaluated",
        "note": None,
        "relevance_score_out_of_10": score_10,
        "evidence_consistency_score": round(score_10 * 10.0, 2),
        "stated_interests": [
            {"interest": d["interest"], "source_type": d["source_type"], "source_section": d["source_section"]}
            for d in interest_details
        ],
        "listed_skills": listed_skills,
        "demonstrated_skills": demonstrated_skills,
        "evidence_map": evidence_map,
        "breakdown": {
            "interests_backed_points": round(interests_backed_pts, 2),
            "skills_used_points": round(skills_used_pts, 2),
            "work_fits_points": round(work_fits_pts, 2),
        },
        "interest_details": interest_details,
        "skills_with_no_evidence": skills_with_no_evidence,
        "unlinked_projects": unlinked_projects,
        "top_three_fixes": fixes[:3],
    }
