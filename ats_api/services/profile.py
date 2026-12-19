"""Configurable ML Role Inference and Experience Timeline Analysis."""

from __future__ import annotations

import json
import os
import pickle
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from .config_loader import DomainTaxonomy, get_default_domain_taxonomy

CORPUS_PATH = Path(__file__).resolve().parents[1] / "resume_corpus.json"
DEFAULT_ML_ARTIFACT = Path(__file__).resolve().parents[1] / "models" / "role_classifier.v1.pkl"

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10,
    "nov": 11, "november": 11, "dec": 12, "december": 12,
}


class MLRoleClassifier:
    """TF-IDF + LogisticRegression + LSA role classifier loaded from packaged artifact or DomainTaxonomy."""

    def __init__(self, taxonomy: Optional[DomainTaxonomy] = None, artifact_path: Optional[Path | str] = None) -> None:
        target_artifact = Path(artifact_path or os.getenv("ATS_ML_MODEL_PATH") or DEFAULT_ML_ARTIFACT)
        if taxonomy is None and target_artifact.exists():
            with open(target_artifact, "rb") as f:
                art = pickle.load(f)
            self.model_version = str(art.get("version", "1.0.0"))
            self.vectorizer = art["vectorizer"]
            self.classifier = art["classifier"]
            self.svd = art["svd"]
            self.anchor_roles = art["anchor_roles"]
            self.anchor_lsa = art["anchor_lsa"]
            tax_anchors = get_default_domain_taxonomy().role_anchors
            self.role_anchors = {r: tax_anchors.get(r, r) for r in self.anchor_roles}
            self.anchor_tfidf = self.vectorizer.transform([self.role_anchors[r] for r in self.anchor_roles])
            return

        tax = taxonomy or get_default_domain_taxonomy()
        self.model_version = f"dynamic-{tax.version}"
        self.role_anchors = tax.role_anchors

        texts: List[str] = []
        labels: List[str] = []

        if CORPUS_PATH.exists():
            with open(CORPUS_PATH, encoding="utf-8") as f:
                corpus = json.load(f)
            for item in corpus:
                role = item.get("role", "General / Software Professional")
                if role == "General / Software Professional":
                    continue
                texts.append(f"{item.get('text', '')} {item.get('skills_raw', '')}")
                labels.append(role)

        for role, anchor_text in self.role_anchors.items():
            for _ in range(6):
                texts.append(anchor_text)
                labels.append(role)

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,
            stop_words="english",
        )
        X = self.vectorizer.fit_transform(texts)
        self.classifier = LogisticRegression(max_iter=600, class_weight="balanced", C=1.5)
        self.classifier.fit(X, labels)

        n_comp = min(32, X.shape[0] - 1, X.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=max(4, n_comp), random_state=42)
        self.svd.fit(X)

        self.anchor_roles = list(self.role_anchors.keys())
        anchor_X = self.vectorizer.transform([self.role_anchors[r] for r in self.anchor_roles])
        self.anchor_tfidf = anchor_X
        self.anchor_lsa = self.svd.transform(anchor_X)

    def infer_role_with_candidates(
        self,
        flat_text: str,
        entities: Dict[str, List[str]],
        target_role: Optional[str] = None,
    ) -> Tuple[Optional[str], float, List[Dict[str, object]]]:
        """Infer likely role (including Full-Stack when Backend+Frontend co-occur) and return top 2 candidates."""
        if target_role and target_role.strip():
            tr = target_role.strip()
            known_match = next((k for k in self.role_anchors if k.casefold() == tr.casefold()), None)
            if known_match:
                return known_match, 1.0, [{"role": known_match, "confidence": 1.0}]
            # Unknown role supplied: preserve verbatim; map to closest supported family only when evidence is strong (>= 0.48)
            skill_count = len(entities.get("SKILL", [])) + len(entities.get("CANDIDATE_TERM", []))
            desig_count = len(entities.get("DESIGNATION", []))
            if len(flat_text.split()) >= 15 and (skill_count >= 2 or desig_count > 0):
                vec = self.vectorizer.transform([f"{tr} {flat_text}"])
                probs = self.classifier.predict_proba(vec)[0]
                classes = list(self.classifier.classes_)
                lsa_vec = self.svd.transform(vec)
                lsa_sims = cosine_similarity(lsa_vec, self.anchor_lsa)[0]
                lsa_map = {role: float(max(0.0, sim)) for role, sim in zip(self.anchor_roles, lsa_sims)}
                scored = sorted(
                    ((cls, 0.65 * float(prob) + 0.35 * lsa_map.get(cls, 0.15)) for cls, prob in zip(classes, probs)),
                    key=lambda x: -x[1],
                )
                candidates = [{"role": r, "confidence": round(min(0.99, s), 3)} for r, s in scored[:2]]
                if candidates and candidates[0]["confidence"] >= 0.48:
                    return None, candidates[0]["confidence"], candidates
                return None, 0.0, candidates
            return None, 0.0, []

        skill_count = len(entities.get("SKILL", [])) + len(entities.get("CANDIDATE_TERM", []))
        desig_count = len(entities.get("DESIGNATION", []))
        if len(flat_text.split()) < 15 or (skill_count < 2 and desig_count == 0):
            return None, 0.0, []

        desig_boost = " ".join(entities.get("DESIGNATION", []))
        weighted_query = f"{flat_text} {desig_boost}".strip()

        vec = self.vectorizer.transform([weighted_query])
        probs = self.classifier.predict_proba(vec)[0]
        classes = [str(c) for c in self.classifier.classes_]

        tfidf_sims = cosine_similarity(vec, self.anchor_tfidf)[0]
        tfidf_map = {role: float(max(0.0, sim)) for role, sim in zip(self.anchor_roles, tfidf_sims)}
        lsa_vec = self.svd.transform(vec)
        lsa_sims = cosine_similarity(lsa_vec, self.anchor_lsa)[0]
        lsa_map = {role: float(max(0.0, sim)) for role, sim in zip(self.anchor_roles, lsa_sims)}

        scored: List[Tuple[str, float, float]] = []
        for cls, prob in zip(classes, probs):
            lsa_sim = lsa_map.get(cls, 0.15)
            tfidf_sim = tfidf_map.get(cls, 0.10)
            blended = 0.65 * float(prob) + 0.20 * tfidf_sim + 0.15 * lsa_sim
            scored.append((cls, blended, lsa_sim))
        scored.sort(key=lambda x: -x[1])

        best_role, best_score, best_lsa = scored[0]
        if best_score < 0.28 and best_lsa < 0.22:
            return None, round(best_score, 3), []

        # Full-stack recognition: explicit title or strong co-occurring Backend + Frontend signals
        top2_names = {scored[0][0], scored[1][0]} if len(scored) >= 2 else {best_role}
        if re.search(r"\bfull[\s-]?stack\b", flat_text, re.I) or (
            top2_names == {"Backend Software Engineer", "Frontend Developer"}
            and abs(scored[0][1] - scored[1][1]) <= 0.06
            and "Full-Stack Engineer" in self.role_anchors
        ):
            fs_score = min(0.99, round(max(best_score, 0.55), 3))
            top_roles = [
                {"role": "Full-Stack Engineer", "confidence": fs_score},
                {"role": best_role if best_role != "Full-Stack Engineer" else scored[1][0], "confidence": round(min(0.99, scored[1][1]), 3)},
            ]
            return "Full-Stack Engineer", fs_score, top_roles

        top_roles = [
            {"role": r, "confidence": round(min(0.99, s), 3)}
            for r, s, _ in scored[:2]
        ]
        return best_role, round(min(0.99, best_score), 3), top_roles

    def infer_role(
        self,
        flat_text: str,
        entities: Dict[str, List[str]],
        target_role: Optional[str] = None,
    ) -> Tuple[Optional[str], float]:
        role, conf, _ = self.infer_role_with_candidates(flat_text, entities, target_role=target_role)
        return role, conf


@lru_cache(maxsize=1)
def get_role_classifier() -> MLRoleClassifier:
    return MLRoleClassifier()


def _parse_ym(token: str, extra_months: Optional[Dict[str, int]] = None) -> Optional[Tuple[int, int]]:
    token = token.strip().lower()
    if token in {"present", "current", "now", "till date", "to date", "heute", "aktuell", "présent", "present", "actuel", "actualidad", "presente"}:
        now = datetime.now()
        return (now.year, now.month)
    months_map = {**_MONTHS, **(extra_months or {})}
    m = re.match(r"([a-zà-öø-ÿ]+)\.?\s*[-/]?\s*((?:19|20)\d{2})$", token)
    if m and m.group(1) in months_map:
        return (int(m.group(2)), months_map[m.group(1)])
    m2 = re.match(r"(0?[1-9]|1[0-2])[/\-]((?:19|20)\d{2})$", token)
    if m2:
        return (int(m2.group(2)), int(m2.group(1)))
    m3 = re.match(r"((?:19|20)\d{2})$", token)
    if m3:
        return (int(m3.group(1)), 6)
    return None


def analyze_experience_timeline(
    experience_text: str,
    full_text: str,
    education_text: str = "",
    extra_months: Optional[Dict[str, int]] = None,
) -> Dict[str, object]:
    """Infer work experience only from experience section (excluding education) or explicit duration statements."""
    if experience_text.strip():
        source_text = experience_text
    elif education_text.strip():
        source_text = full_text.replace(education_text, " ")
    else:
        source_text = full_text

    months_map = {**_MONTHS, **(extra_months or {})}
    month_alts = "|".join(re.escape(m) for m in sorted(months_map.keys(), key=len, reverse=True))
    pattern = re.compile(
        rf"\b((?:(?:{month_alts})\.?\s+)?(?:19|20)\d{{2}}|(?:0?[1-9]|1[0-2])[/-](?:19|20)\d{{2}})\s*(?:-|–|—|to|bis|au|a)\s*"
        rf"((?:(?:{month_alts})\.?\s+)?(?:19|20)\d{{2}}|(?:0?[1-9]|1[0-2])[/-](?:19|20)\d{{2}}|Present|Current|Now|Heute|Aktuell|Présent|Actuel|Actualidad|Presente)\b",
        re.I,
    )

    observed_ranges: List[str] = []
    intervals: List[Tuple[int, int]] = []
    formats_used = set()

    for start_str, end_str in pattern.findall(source_text):
        observed_ranges.append(f"{start_str.strip()} - {end_str.strip()}")
        if re.search(r"[a-z]{3,}", start_str, re.I):
            formats_used.add("Month YYYY")
        elif "/" in start_str:
            formats_used.add("MM/YYYY")
        else:
            formats_used.add("YYYY")

        s_ym = _parse_ym(start_str, extra_months=extra_months)
        e_ym = _parse_ym(end_str, extra_months=extra_months)
        if s_ym and e_ym:
            s_m = s_ym[0] * 12 + s_ym[1]
            e_m = e_ym[0] * 12 + e_ym[1]
            if e_m >= s_m:
                intervals.append((s_m, max(s_m + 1, e_m)))

    merged: List[Tuple[int, int]] = []
    for s, e in sorted(intervals):
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))

    total_months = sum(e - s for s, e in merged)
    explicit_years = [
        float(y) for y in re.findall(r"\b(\d+(?:\.\d+)?)\+?\s+years?\s+(?:of\s+)?experience\b", full_text, re.I)
    ]

    has_year_only = "YYYY" in formats_used
    if total_months > 0:
        estimated_years: Optional[float] = round(total_months / 12.0, 1)
        derivation = f"Derived from {len(observed_ranges)} employment date range(s) (merged overlaps; education dates excluded)."
        if has_year_only:
            derivation += " Year-only date ranges detected; duration is an approximate estimate."
    elif explicit_years:
        estimated_years = round(max(explicit_years), 1)
        derivation = "Derived from explicit years-of-experience statement in resume."
    else:
        estimated_years = None
        derivation = "Insufficient evidence: no employment date ranges or explicit duration statements found."

    is_intern_or_trainee = bool(re.search(r"\b(intern|internship|trainee|fresher|student)\b", source_text + " " + full_text[:400], re.I))

    formatting_issues: List[str] = []
    if len(formats_used) > 1:
        formatting_issues.append(
            f"Mixed date formats detected ({', '.join(sorted(formats_used))}); standardize to 'MMM YYYY'."
        )

    return {
        "observed_date_ranges": observed_ranges[:12],
        "estimated_years_experience": estimated_years,
        "derivation": derivation,
        "ambiguous_or_approximate": has_year_only,
        "is_intern_or_trainee": is_intern_or_trainee,
        "formatting_issues": formatting_issues,
    }
