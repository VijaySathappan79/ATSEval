"""Pluggable NLP & Rule-Based Entity Extraction, Normalization, and Candidate Term Preservation."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from .config_loader import DomainTaxonomy, get_default_domain_taxonomy
from .providers import EntityExtractorProvider

_INTEREST_CLAUSE_RE = re.compile(
    r"\b(?:interested\s+in|interest\s+in|areas?\s+of\s+interest(?:\s+include)?|passionate\s+about|focus(?:ed|ing)?\s+on\s+learning)\s+[^.!?\n]+",
    re.I,
)


def strip_interest_clauses(text: str) -> str:
    """Mask explicit interest statements so stated interests are never misclassified as skills."""
    return _INTEREST_CLAUSE_RE.sub(" ", text)


def norm_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def count_term(text: str, term: str) -> int:
    prefix = r"(?<!\w)" if term.startswith(".") else r"(?<![\w.])"
    return len(re.findall(prefix + re.escape(term) + r"(?!\w)", text, re.I))


def extract_contact_details(raw_text: str) -> Dict[str, Optional[str]]:
    """Deterministic format extraction for email, phone, LinkedIn, GitHub, and portfolio URLs."""
    email_m = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", raw_text)
    phone = None
    for pm in re.finditer(r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)\d{3,5}(?:[\s.-]?\d{2,5})?(?!\d)", raw_text):
        digits = re.sub(r"\D", "", pm.group(0))
        if 10 <= len(digits) <= 13:
            phone = pm.group(0).strip()
            break
    linkedin_m = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+/?", raw_text, re.I)
    github_m = re.search(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_.-]+/?", raw_text, re.I)
    urls = re.findall(r"https?://[^\s,)>]+", raw_text, re.I)
    portfolio = next(
        (u for u in urls if "linkedin.com" not in u.lower() and "github.com" not in u.lower()),
        None,
    )
    # Detect City, State/Country in first 8 header lines (supports Unicode diacritics)
    header_block = "\n".join(raw_text.splitlines()[:8])
    loc_m = re.search(
        r"\b([A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+(?:\s+[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+)?,\s*(?:[A-Z]{2}|[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+(?:\s+[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+)?))\b",
        header_block,
    )
    location = loc_m.group(1) if loc_m else None
    return {
        "email": email_m.group(0) if email_m else None,
        "phone": phone,
        "linkedin": linkedin_m.group(0) if linkedin_m else None,
        "github": github_m.group(0) if github_m else None,
        "portfolio": portfolio,
        "location": location,
    }


def _dedup_normalized(values: List[str]) -> List[str]:
    seen: Dict[str, str] = {}
    for val in values:
        clean_val = re.sub(r"\s+", " ", val).strip()
        if not clean_val:
            continue
        key = norm_token(clean_val)
        if not key:
            continue
        if key not in seen or (clean_val.istitle() and not seen[key].istitle()):
            seen[key] = clean_val
    return sorted(seen.values(), key=str.casefold)


class SpacyEntityExtractor:
    """Adapter wrapping any loaded spaCy Language pipeline as an EntityExtractorProvider."""

    LABEL_MAP = {
        "SKILLS": "SKILL",
        "SKILL": "SKILL",
        "COMPANIES_WORKED_AT": "ORG",
        "COLLEGE_NAME": "ORG",
        "ORG": "ORG",
        "DESIGNATION": "DESIGNATION",
        "DEGREE": "DEGREE",
        "GRADUATION_YEAR": "DATE",
        "LOCATION": "GPE",
        "GPE": "GPE",
    }

    def __init__(self, nlp) -> None:
        self.nlp = nlp

    def extract(self, flat_text: str, raw_text: str) -> Dict[str, List[str]]:
        grouped: Dict[str, List[str]] = defaultdict(list)
        if self.nlp is None:
            return grouped
        try:
            for ent in self.nlp(flat_text[:10000]).ents:
                mapped = self.LABEL_MAP.get(ent.label_, ent.label_)
                val = ent.text.strip()
                if val and len(val) > 1 and mapped not in {"UNKNOWN", "NAME", "EMAIL_ADDRESS"}:
                    grouped[mapped].append(val)
        except Exception:
            pass
        return grouped


class TaxonomyAndCandidateExtractor:
    """Configurable taxonomy matcher + general candidate-term extractor for unfamiliar technologies."""

    def __init__(self, taxonomy: Optional[DomainTaxonomy] = None) -> None:
        self.taxonomy = taxonomy or get_default_domain_taxonomy()

    def extract(self, flat_text: str, raw_text: str) -> Dict[str, List[str]]:
        grouped: Dict[str, List[str]] = defaultdict(list)
        known_norms = set()

        # 1. Configurable taxonomy & alias matching (longest-span first; ignore URLs/emails and interest clauses)
        masked_text = re.sub(r"https?://\S+|\S+@\S+", " ", strip_interest_clauses(flat_text), flags=re.I)
        for term in self.taxonomy.all_skills:
            matched = count_term(masked_text, term) > 0
            if not matched:
                matched = any(
                    count_term(masked_text, alias) > 0
                    for alias in self.taxonomy.aliases.get(term.casefold(), [])
                )
            if matched:
                known_norms.add(norm_token(term))
                cat = self.taxonomy.category_for(term)
                if cat == "certification":
                    grouped["CERTIFICATION"].append(term)
                else:
                    grouped["SKILL"].append(term)
                # Mask matched spans so constituent sub-tokens (e.g. 'REST' in 'REST API') are not double-counted
                prefix = r"(?<!\w)" if term.startswith(".") else r"(?<![\w.])"
                masked_text = re.sub(prefix + re.escape(term) + r"(?!\w)", " ", masked_text, flags=re.I)
                for alias in self.taxonomy.aliases.get(term.casefold(), []):
                    a_prefix = r"(?<!\w)" if alias.startswith(".") else r"(?<![\w.])"
                    masked_text = re.sub(a_prefix + re.escape(alias) + r"(?!\w)", " ", masked_text, flags=re.I)

        # 2. Explicit degree patterns (require dots for B.E./M.E. so 'me'/'be' never match)
        for deg in re.findall(
            r"\b(?:B\.?Tech|M\.?Tech|B\.E\.?|M\.E\.?|B\.?Sc|M\.?Sc|BCA|MCA|MBA|BBA|B\.?Com|M\.?Com|Ph\.?D\.?|"
            r"Bachelor(?:'s)?(?:\s+of\s+[A-Za-z& ]{2,35})?|Master(?:'s)?(?:\s+of\s+[A-Za-z& ]{2,35})?)\b",
            raw_text,
            re.I,
        ):
            grouped["DEGREE"].append(deg)

        for dt in re.findall(
            r"\b(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+(?:19|20)\d{2}|(?:19|20)\d{2})\b",
            raw_text,
            re.I,
        ):
            grouped["DATE"].append(dt)

        # Preserve unfamiliar CamelCase, alphanumeric-with-digits (e.g. EC2, S3), or symbol-tagged terms;
        # avoid matching generic all-caps words/headers/names like ABOUT, ME, WORK, KARTHIK, CGPA.
        stop_words = {w.casefold() for w in self.taxonomy.non_skill_stop_words}
        for cand in re.findall(
            r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{1,4}[0-9]+[A-Za-z0-9]*|[A-Za-z]+[+#][+#]?)\b",
            flat_text,
        ):
            c_norm = norm_token(cand)
            if (
                len(cand) >= 2
                and c_norm not in known_norms
                and cand.casefold() not in stop_words
            ):
                grouped["CANDIDATE_TERM"].append(cand)

        return grouped


def extract_entities(
    flat_text: str,
    raw_text: str,
    nlp=None,
    taxonomy: Optional[DomainTaxonomy] = None,
    extra_extractors: Optional[List[EntityExtractorProvider]] = None,
) -> Tuple[Dict[str, List[str]], Dict[str, Optional[str]]]:
    """Run pluggable NLP/taxonomy extractors, normalize aliases, and preserve candidate terms."""
    tax = taxonomy or get_default_domain_taxonomy()
    providers: List[EntityExtractorProvider] = []
    if nlp is not None:
        providers.append(SpacyEntityExtractor(nlp))
    providers.append(TaxonomyAndCandidateExtractor(tax))
    if extra_extractors:
        providers.extend(extra_extractors)

    grouped: Dict[str, List[str]] = defaultdict(list)
    for provider in providers:
        for lbl, vals in provider.extract(flat_text, raw_text).items():
            grouped[lbl].extend(vals)

    # Normalize any alias returned by external NLP providers into canonical taxonomy terms
    alias_lookup: Dict[str, str] = {}
    for canonical, alias_list in tax.aliases.items():
        for a in alias_list:
            alias_lookup[norm_token(a)] = canonical

    if "SKILL" in grouped:
        normalized_skills = []
        for s in grouped["SKILL"]:
            canon = alias_lookup.get(norm_token(s))
            if canon:
                match = next((t for t in tax.all_skills if t.casefold() == canon.casefold()), s)
                normalized_skills.append(match)
            else:
                normalized_skills.append(s)
        grouped["SKILL"] = normalized_skills

    contact = extract_contact_details(raw_text)
    if contact["email"]:
        grouped["EMAIL"].append(contact["email"])
    if contact["phone"]:
        grouped["PHONE"].append(contact["phone"])
    if contact["linkedin"]:
        grouped["LINKEDIN"].append(contact["linkedin"])
    if contact["github"]:
        grouped["GITHUB"].append(contact["github"])
    if contact["portfolio"]:
        grouped["PORTFOLIO"].append(contact["portfolio"])
    if contact.get("location"):
        grouped["GPE"].append(contact["location"])

    # Filter GPE so only header-line locations are kept and degree tokens (e.g. 'B.Tech') are never treated as places
    if "GPE" in grouped:
        header_lower = "\n".join(raw_text.splitlines()[:8]).casefold()
        degree_re = re.compile(r"\b(?:B\.?Tech|M\.?Tech|B\.E\.?|M\.E\.?|B\.?Sc|M\.?Sc|BCA|MCA|MBA|Ph\.?D)\b", re.I)
        grouped["GPE"] = [
            g for g in grouped["GPE"]
            if g.casefold() in header_lower and not degree_re.search(g)
        ]

    ordered_labels = [
        "SKILL", "CANDIDATE_TERM", "DESIGNATION", "ORG", "DEGREE", "CERTIFICATION",
        "DATE", "GPE", "EMAIL", "PHONE", "LINKEDIN", "GITHUB", "PORTFOLIO",
    ]
    result: Dict[str, List[str]] = {}
    for lbl in ordered_labels:
        deduped = _dedup_normalized(grouped.get(lbl, []))
        if deduped:
            result[lbl] = deduped
    for lbl, vals in sorted(grouped.items()):
        if lbl not in result:
            deduped = _dedup_normalized(vals)
            if deduped:
                result[lbl] = deduped

    return result, contact
