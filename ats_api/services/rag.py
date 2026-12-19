"""Versioned, Re-indexable RAG Retriever over Configurable Knowledge Base."""

from __future__ import annotations

import os
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config_loader import (
    RAGKnowledgeBase,
    get_default_domain_taxonomy,
    get_default_interests_relevance_config,
    get_default_rag_kb,
)
from .entities import count_term, norm_token

DEFAULT_RAG_INDEX = Path(__file__).resolve().parents[1] / "models" / "rag_index.v1.pkl"


class CuratedRAGRetriever:
    """Offline TF-IDF + LSA retriever loaded from packaged index or RAGKnowledgeBase."""

    def __init__(self, kb: Optional[RAGKnowledgeBase] = None, index_path: Optional[Path | str] = None) -> None:
        target_index = Path(index_path or os.getenv("ATS_RAG_INDEX_PATH") or DEFAULT_RAG_INDEX)
        if kb is None and target_index.exists():
            with open(target_index, "rb") as f:
                art = pickle.load(f)
            self.kb = RAGKnowledgeBase(
                version=str(art["kb_version"]),
                role_benchmarks=art["role_benchmarks"],
                playbook_docs=art["docs"],
            )
            self.docs = art["docs"]
            self.vectorizer = art["vectorizer"]
            self.svd = art["svd"]
            self.doc_lsa = art["doc_lsa"]
            self.doc_tfidf = art["doc_tfidf"] if "doc_tfidf" in art else self.vectorizer.transform([d["text"] for d in self.docs])
            return

        self.kb = kb or get_default_rag_kb()
        self.docs: List[Dict[str, str]] = list(self.kb.playbook_docs)
        for role, bench in self.kb.role_benchmarks.items():
            self.docs.append({
                "source_id": str(bench["source_id"]),
                "category": "keywords",
                "title": str(bench["title"]),
                "role": role,
                "text": f"{role}: core skills {', '.join(bench['core_skills'])}. {bench['guidance']}",
            })

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        mat = self.vectorizer.fit_transform([d["text"] for d in self.docs])
        self.doc_tfidf = mat
        n_comp = min(10, mat.shape[0] - 1, mat.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=max(2, n_comp), random_state=42)
        self.doc_lsa = self.svd.fit_transform(mat)

    @property
    def kb_version(self) -> str:
        return self.kb.version

    def retrieve(
        self,
        query: str,
        role: Optional[str] = None,
        category: Optional[str] = None,
        top_k: int = 3,
    ) -> List[Dict[str, object]]:
        """Hybrid TF-IDF + LSA retrieval with role-affinity boost."""
        if not query.strip():
            return []
        q_tfidf = self.vectorizer.transform([query])
        tfidf_sims = cosine_similarity(q_tfidf, self.doc_tfidf)[0]
        q_lsa = self.svd.transform(q_tfidf)
        lsa_sims = cosine_similarity(q_lsa, self.doc_lsa)[0]

        scored = []
        for idx, (t_sim, l_sim) in enumerate(zip(tfidf_sims, lsa_sims)):
            doc = self.docs[idx]
            if doc["role"] != "general" and (role is None or doc["role"] != role):
                continue
            if category and doc["category"] != category:
                continue
            hybrid = 0.55 * float(t_sim) + 0.45 * max(0.0, float(l_sim))
            if role and doc["role"] == role:
                hybrid += 0.12
            if hybrid < 0.05:
                continue
            scored.append((hybrid, doc))

        scored.sort(key=lambda x: -x[0])
        return [
            {
                "source_id": doc["source_id"],
                "title": doc["title"],
                "category": doc["category"],
                "text": doc["text"],
                "score": round(min(1.0, sim), 3),
            }
            for sim, doc in scored[:top_k]
        ]

    def missing_role_keywords(self, role: Optional[str], flat_text: str, limit: int = 5) -> List[str]:
        if not role or role not in self.kb.role_benchmarks:
            return []
        bench = self.kb.role_benchmarks[role]
        candidates = list(bench.get("core_skills", [])) + list(bench.get("bonus_skills", []))
        tax = get_default_domain_taxonomy()
        stack_cfg = get_default_interests_relevance_config().get("stack_expansions", {})

        stack_triggers: Dict[str, List[str]] = {}
        for stack_name, s_data in stack_cfg.items():
            names = [stack_name] + list(s_data.get("aliases", []))
            for comp in list(s_data.get("direct_components", [])) + list(s_data.get("inferred_components", [])):
                stack_triggers.setdefault(norm_token(comp), []).extend(names)

        missing: List[str] = []
        for kw in candidates:
            if count_term(flat_text, kw) > 0:
                continue
            if any(count_term(flat_text, alias) > 0 for alias in tax.aliases.get(kw.casefold(), [])):
                continue
            if any(count_term(flat_text, sn) > 0 for sn in stack_triggers.get(norm_token(kw), [])):
                continue
            missing.append(kw)
        return missing[:limit]


@lru_cache(maxsize=1)
def get_rag_retriever() -> CuratedRAGRetriever:
    return CuratedRAGRetriever()


def rag_status() -> Dict[str, object]:
    llm_provider = os.getenv("ATS_LLM_PROVIDER", "").strip() or None
    llm_configured = bool(llm_provider and os.getenv("ATS_LLM_API_KEY", "").strip())
    kb = get_default_rag_kb()
    return {
        "kb_version": kb.version,
        "local_rag_ready": True,
        "llm_provider": llm_provider,
        "llm_configured": llm_configured,
    }
