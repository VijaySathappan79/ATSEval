"""Dense Semantic Intelligence Engine (Zero-Key Word+Char SVD Embeddings & Optional Provider Embeddings)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

from .ai_providers import AIProvider, get_ai_provider
from .config_loader import (
    DomainTaxonomy,
    get_default_domain_taxonomy,
    get_default_interests_relevance_config,
    get_default_rag_kb,
)

CORPUS_PATH = Path(__file__).resolve().parents[1] / "resume_corpus.json"


class LocalDenseSemanticEngine:
    """Internal dense embedding engine combining word n-grams, char_wb subwords, and TruncatedSVD."""

    def __init__(self, taxonomy: Optional[DomainTaxonomy] = None) -> None:
        self.tax = taxonomy or get_default_domain_taxonomy()
        self.ir_cfg = get_default_interests_relevance_config()
        self.kb = get_default_rag_kb()

        seed_docs: List[str] = []
        # 1. Role anchors & benchmarks
        self.role_names: List[str] = []
        self.role_texts: List[str] = []
        for role, anchor in self.tax.role_anchors.items():
            bench = self.kb.role_benchmarks.get(role, {})
            bench_txt = f"{' '.join(bench.get('core_skills', []))} {' '.join(bench.get('bonus_skills', []))} {bench.get('guidance', '')}"
            full_role_doc = f"{role}. {anchor} {bench_txt}".strip()
            self.role_names.append(role)
            self.role_texts.append(full_role_doc)
            seed_docs.append(full_role_doc)

        # 2. Areas of interest & related tasks/skills
        for area, adata in self.ir_cfg.get("areas_of_interest", {}).items():
            area_doc = (
                f"{area}. {' '.join(adata.get('header_aliases', []))} "
                f"{' '.join(adata.get('related_skills', []))} {' '.join(adata.get('related_tasks', []))}"
            )
            seed_docs.append(area_doc)

        # 3. Playbook docs
        for doc in self.kb.playbook_docs:
            seed_docs.append(f"{doc.get('title', '')}. {doc.get('text', '')}")

        # 4. Labeled corpus samples (if present) for richer semantic geometry
        if CORPUS_PATH.exists():
            try:
                corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
                for rec in corpus[:250]:
                    txt = f"{rec.get('role', '')} {rec.get('skills_raw', '')} {rec.get('text', '')}".strip()
                    if txt:
                        seed_docs.append(txt)
            except Exception:
                pass

        self.union = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=6000, sublinear_tf=True, stop_words="english")),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=6000, sublinear_tf=True)),
            ]
        )
        sparse_mat = self.union.fit_transform(seed_docs)
        n_comp = min(64, max(8, sparse_mat.shape[0] - 1), max(8, sparse_mat.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        self.svd.fit(sparse_mat)
        self.role_embeddings = self.embed(self.role_texts)

    def embed(self, texts: List[str], ai_provider: Optional[AIProvider] = None) -> np.ndarray:
        """Encode texts into L2-normalized dense semantic vectors."""
        if not texts:
            return np.zeros((0, self.svd.n_components), dtype=float)
        provider = ai_provider or get_ai_provider()
        if provider.provider_name != "internal_semantic_engine":
            ext_vecs, _ = provider.embed_texts(texts)
            if ext_vecs and len(ext_vecs) == len(texts):
                arr = np.asarray(ext_vecs, dtype=float)
                return normalize(arr)
        sparse = self.union.transform(texts)
        dense = self.svd.transform(sparse)
        return normalize(dense)

    def similarity(self, text_a: str, text_b: str) -> float:
        if not text_a.strip() or not text_b.strip():
            return 0.0
        vecs = self.embed([text_a, text_b])
        sim = float(cosine_similarity(vecs[0:1], vecs[1:2])[0][0])
        return max(0.0, min(1.0, sim))

    def match_role_competencies(self, resume_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not resume_text.strip() or not self.role_names:
            return []
        q_vec = self.embed([resume_text])
        sims = cosine_similarity(q_vec, self.role_embeddings)[0]
        ranked = sorted(zip(self.role_names, sims), key=lambda x: -float(x[1]))
        return [
            {"role": r, "semantic_score": round(max(0.0, float(s)), 4)}
            for r, s in ranked[:top_k]
        ]

    def detect_semantic_skill_equivalences(
        self,
        resume_text: str,
        target_terms: List[str],
        threshold: float = 0.38,
    ) -> List[Dict[str, Any]]:
        """Detect contextual semantic relatedness between resume clauses and target competencies."""
        if not resume_text.strip() or not target_terms:
            return []
        clauses = [c.strip() for c in resume_text.replace("\n", ". ").split(".") if len(c.strip().split()) >= 3][:40]
        if not clauses:
            clauses = [resume_text[:400]]
        clause_vecs = self.embed(clauses)
        term_vecs = self.embed(target_terms)
        sim_mat = cosine_similarity(term_vecs, clause_vecs)

        matches: List[Dict[str, Any]] = []
        for idx, term in enumerate(target_terms):
            best_c_idx = int(np.argmax(sim_mat[idx]))
            best_sim = float(sim_mat[idx][best_c_idx])
            if best_sim >= threshold:
                matches.append(
                    {
                        "target_competency": term,
                        "supporting_clause": clauses[best_c_idx][:160],
                        "semantic_similarity": round(best_sim, 3),
                        "match_type": "semantic_equivalence",
                    }
                )
        return matches

    def score_jd_semantic_alignment(
        self,
        resume_text: str,
        job_description: str,
        experience_text: str = "",
        projects_text: str = "",
    ) -> Dict[str, Any]:
        """Evaluate overall, experience-level, and project-level semantic alignment to a JD."""
        if not resume_text.strip() or not job_description.strip():
            return {
                "overall_semantic_similarity": 0.0,
                "experience_semantic_similarity": 0.0,
                "projects_semantic_similarity": 0.0,
            }
        jd_vec = self.embed([job_description])
        res_sim = float(cosine_similarity(self.embed([resume_text]), jd_vec)[0][0])
        exp_sim = float(cosine_similarity(self.embed([experience_text]), jd_vec)[0][0]) if experience_text.strip() else 0.0
        proj_sim = float(cosine_similarity(self.embed([projects_text]), jd_vec)[0][0]) if projects_text.strip() else 0.0
        return {
            "overall_semantic_similarity": round(max(0.0, res_sim) * 100.0, 2),
            "experience_semantic_similarity": round(max(0.0, exp_sim) * 100.0, 2),
            "projects_semantic_similarity": round(max(0.0, proj_sim) * 100.0, 2),
        }


@lru_cache(maxsize=1)
def get_semantic_engine() -> LocalDenseSemanticEngine:
    return LocalDenseSemanticEngine()
