"""Versioned Configuration Loader for Domain Taxonomy, Scoring Weights, and RAG KB."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


@dataclass(frozen=True)
class DomainTaxonomy:
    version: str
    skills_by_category: Dict[str, List[str]]
    aliases: Dict[str, List[str]]
    role_anchors: Dict[str, str]
    section_vocabularies: Dict[str, Dict[str, List[str]]]
    action_verbs: Dict[str, List[str]]
    non_skill_stop_words: List[str] = field(default_factory=list)

    @property
    def all_skills(self) -> List[str]:
        combined = []
        for items in self.skills_by_category.values():
            combined.extend(items)
        return sorted(set(combined), key=len, reverse=True)

    def category_for(self, term: str) -> Optional[str]:
        low = term.casefold()
        for cat, items in self.skills_by_category.items():
            if any(low == item.casefold() for item in items):
                return cat
        return None


@dataclass(frozen=True)
class ScoringConfig:
    version: str
    mode_weights: Dict[str, Dict[str, str]]
    overall_weights: Dict[str, float]
    structure_weights: Dict[str, Any]
    keyword_weights: Dict[str, Any]
    impact_weights: Dict[str, Any]
    readability_weights: Dict[str, Any]
    consistency_weights: Dict[str, float]
    dimension_criteria: Dict[str, str]


@dataclass(frozen=True)
class RAGKnowledgeBase:
    version: str
    role_benchmarks: Dict[str, Dict[str, Any]]
    playbook_docs: List[Dict[str, str]]


def load_domain_taxonomy(path: Optional[Path | str] = None) -> DomainTaxonomy:
    target = Path(path or os.getenv("ATS_DOMAIN_CONFIG_PATH") or (CONFIG_DIR / "domain_taxonomy.v1.json"))
    data = json.loads(target.read_text(encoding="utf-8"))
    return DomainTaxonomy(
        version=str(data["version"]),
        skills_by_category=data["skills_by_category"],
        aliases=data["aliases"],
        role_anchors=data["role_anchors"],
        section_vocabularies=data["section_vocabularies"],
        action_verbs=data["action_verbs"],
        non_skill_stop_words=data.get("non_skill_stop_words", []),
    )


def load_scoring_config(path: Optional[Path | str] = None) -> ScoringConfig:
    target = Path(path or os.getenv("ATS_SCORING_CONFIG_PATH") or (CONFIG_DIR / "scoring_config.v2.json"))
    data = json.loads(target.read_text(encoding="utf-8"))
    return ScoringConfig(
        version=str(data["version"]),
        mode_weights=data.get("mode_weights", {}),
        overall_weights=data["overall_weights"],
        structure_weights=data["structure_weights"],
        keyword_weights=data["keyword_weights"],
        impact_weights=data["impact_weights"],
        readability_weights=data["readability_weights"],
        consistency_weights=data.get("consistency_weights", {"corroboration": 0.4, "relevance": 0.6}),
        dimension_criteria=data.get("dimension_criteria", {}),
    )


def load_rag_kb(path: Optional[Path | str] = None) -> RAGKnowledgeBase:
    target = Path(path or os.getenv("ATS_RAG_KB_PATH") or (CONFIG_DIR / "rag_kb.v1.json"))
    data = json.loads(target.read_text(encoding="utf-8"))
    return RAGKnowledgeBase(
        version=str(data["version"]),
        role_benchmarks=data["role_benchmarks"],
        playbook_docs=data["playbook_docs"],
    )


@lru_cache(maxsize=1)
def get_default_domain_taxonomy() -> DomainTaxonomy:
    return load_domain_taxonomy()


@lru_cache(maxsize=1)
def get_default_scoring_config() -> ScoringConfig:
    return load_scoring_config()


@lru_cache(maxsize=1)
def get_default_rag_kb() -> RAGKnowledgeBase:
    return load_rag_kb()


def load_structure_rating_config(path: Optional[Path | str] = None) -> Dict[str, Any]:
    target = Path(path or os.getenv("ATS_STRUCTURE_CONFIG_PATH") or (CONFIG_DIR / "structure_rating.v1.json"))
    return json.loads(target.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_default_structure_rating_config() -> Dict[str, Any]:
    return load_structure_rating_config()


def load_interests_relevance_config(path: Optional[Path | str] = None) -> Dict[str, Any]:
    target = Path(path or os.getenv("ATS_INTERESTS_CONFIG_PATH") or (CONFIG_DIR / "interests_relevance.v1.json"))
    return json.loads(target.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_default_interests_relevance_config() -> Dict[str, Any]:
    return load_interests_relevance_config()


def load_locale_packs(path: Optional[Path | str] = None) -> Dict[str, Any]:
    target = Path(path or os.getenv("ATS_LOCALE_CONFIG_PATH") or (CONFIG_DIR / "locale_packs.v1.json"))
    return json.loads(target.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_default_locale_packs() -> Dict[str, Any]:
    return load_locale_packs()


def load_education_scales_config(path: Optional[Path | str] = None) -> Dict[str, Any]:
    target = Path(path or os.getenv("ATS_EDUCATION_CONFIG_PATH") or (CONFIG_DIR / "education_scales.v1.json"))
    return json.loads(target.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_default_education_scales_config() -> Dict[str, Any]:
    return load_education_scales_config()
