"""Pluggable Provider Interfaces for NLP Entity Extraction, Role Classification, and RAG Retrieval."""

from __future__ import annotations

from typing import Dict, List, Optional, Protocol, Tuple, runtime_checkable


@runtime_checkable
class EntityExtractorProvider(Protocol):
    """Interface for pluggable NLP/NER providers (spaCy, transformers, or rule-based)."""

    def extract(self, flat_text: str, raw_text: str) -> Dict[str, List[str]]:
        ...


@runtime_checkable
class RoleClassifierProvider(Protocol):
    """Interface for pluggable occupation/role inference providers."""

    def infer_role(
        self,
        flat_text: str,
        entities: Dict[str, List[str]],
        target_role: Optional[str] = None,
    ) -> Tuple[Optional[str], float]:
        ...


@runtime_checkable
class KnowledgeRetrieverProvider(Protocol):
    """Interface for pluggable RAG knowledge-base retrievers."""

    @property
    def kb_version(self) -> str:
        ...

    def retrieve(
        self,
        query: str,
        role: Optional[str] = None,
        category: Optional[str] = None,
        top_k: int = 3,
    ) -> List[Dict[str, object]]:
        ...

    def missing_role_keywords(
        self,
        role: Optional[str],
        flat_text: str,
        limit: int = 5,
    ) -> List[str]:
        ...
