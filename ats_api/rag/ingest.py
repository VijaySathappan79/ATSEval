"""RAG Knowledge Ingestion, License/Provenance Validation, Deduplication, Chunking, Indexing & Health Checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ats_api.services.config_loader import CONFIG_DIR, RAGKnowledgeBase, load_rag_kb

DEFAULT_KB_PATH = CONFIG_DIR / "rag_kb.v1.json"
DEFAULT_INDEX_DIR = Path(__file__).resolve().parents[1] / "models"

APPROVED_LICENSES = {"MIT", "Apache-2.0", "CC-BY-4.0", "CC0-1.0", "ESCO-Public", "O*NET-CC-BY-4.0"}


def chunk_text(text: str, chunk_size: int = 350, overlap: int = 50) -> List[str]:
    """Split long knowledge documents into overlapping character chunks at word boundaries."""
    clean = " ".join(text.split())
    if len(clean) <= chunk_size:
        return [clean] if clean else []
    chunks: List[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        if end < len(clean):
            space = clean.rfind(" ", start, end)
            if space > start + chunk_size // 2:
                end = space
        chunks.append(clean[start:end].strip())
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


def validate_and_chunk_kb(
    kb: RAGKnowledgeBase,
    chunk_size: int = 350,
    overlap: int = 50,
    kb_provenance: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Validate provenance/license, deduplicate, and chunk KB documents with an audit report."""
    prov = kb_provenance or {}
    default_source = str(prov.get("source", "Curated ATSEval KB"))
    default_license = str(prov.get("license", "MIT"))
    default_retrieved = str(prov.get("retrieved_at", "2026-12-18"))
    default_lang = str(prov.get("language", "en"))

    docs: List[Dict[str, str]] = []
    rejected_reasons: List[str] = []
    seen_hashes: Set[str] = set()
    duplicate_count = 0
    rejected_count = 0

    def _try_accept(rec: Dict[str, Any], label: str) -> None:
        nonlocal duplicate_count, rejected_count
        lic = str(rec.get("license", default_license)).strip()
        src = str(rec.get("source", default_source)).strip()
        ret = str(rec.get("retrieved_at", default_retrieved)).strip()
        lang = str(rec.get("language", default_lang)).strip()
        text = str(rec.get("text", "")).strip()

        if lic not in APPROVED_LICENSES:
            rejected_count += 1
            rejected_reasons.append(f"{label}: unapproved or missing license '{lic}'")
            return
        if not src or not ret or not text:
            rejected_count += 1
            rejected_reasons.append(f"{label}: missing source, retrieved_at, or text")
            return

        for c_idx, piece in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=overlap)):
            h = hashlib.sha256(piece.casefold().encode("utf-8")).hexdigest()
            if h in seen_hashes:
                duplicate_count += 1
                continue
            seen_hashes.add(h)
            docs.append({
                "source_id": str(rec["source_id"]),
                "chunk_id": f"{rec['source_id']}#c{c_idx}",
                "category": str(rec["category"]),
                "title": str(rec["title"]),
                "role": str(rec["role"]),
                "language": lang,
                "source": src,
                "license": lic,
                "retrieved_at": ret,
                "version": kb.version,
                "text": piece,
            })

    for idx, doc in enumerate(kb.playbook_docs):
        missing = [req for req in ("source_id", "title", "category", "role", "text") if not str(doc.get(req, "")).strip()]
        if missing:
            rejected_count += 1
            rejected_reasons.append(f"playbook[{idx}]: missing {', '.join(missing)}")
            continue
        _try_accept(doc, f"playbook[{doc['source_id']}]")

    for role, bench in kb.role_benchmarks.items():
        if not bench.get("source_id") or not bench.get("core_skills"):
            rejected_count += 1
            rejected_reasons.append(f"role_benchmark[{role}]: missing source_id or core_skills")
            continue
        bench_text = f"{role}: core skills {', '.join(bench['core_skills'])}. {bench.get('guidance', '')}"
        _try_accept({
            "source_id": str(bench["source_id"]),
            "category": "keywords",
            "title": str(bench.get("title", role)),
            "role": role,
            "text": bench_text,
            "license": bench.get("license", default_license),
            "source": bench.get("source", default_source),
            "retrieved_at": bench.get("retrieved_at", default_retrieved),
            "language": bench.get("language", default_lang),
        }, f"role_benchmark[{role}]")

    if not docs:
        raise ValueError(f"Knowledge base produced zero valid indexable chunks. Rejections: {rejected_reasons}")

    audit = {
        "accepted_chunks": len(docs),
        "rejected_count": rejected_count,
        "duplicate_count": duplicate_count,
        "rejected_reasons": rejected_reasons,
    }
    return docs, audit


def evaluate_retrieval(
    docs: List[Dict[str, str]],
    vectorizer: TfidfVectorizer,
    svd: TruncatedSVD,
    doc_lsa,
) -> Dict[str, float]:
    """Evaluate Recall@3 and MRR against representative audit queries."""
    eval_queries = [
        ("quantified achievements metrics percentages", "impact-quantification"),
        ("strong action verbs passive phrases", "action-verbs"),
        ("OCR layout cleanliness hyphenated wraps", "ocr-hygiene"),
        ("standard ATS section headings", "section-structure"),
    ]
    hits_at_3 = 0
    mrr_sum = 0.0
    for query, expected_substr in eval_queries:
        q_lsa = svd.transform(vectorizer.transform([query]))
        sims = cosine_similarity(q_lsa, doc_lsa)[0]
        ranked = [docs[i]["source_id"] for i, _ in sorted(enumerate(sims), key=lambda x: -x[1])]
        rank = next((idx + 1 for idx, sid in enumerate(ranked) if expected_substr in sid), None)
        if rank is not None:
            if rank <= 3:
                hits_at_3 += 1
            mrr_sum += 1.0 / rank
    n = len(eval_queries)
    return {
        "recall_at_3": round(hits_at_3 / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "eval_queries": n,
    }


def check_index_health(index_path: Path) -> Dict[str, Any]:
    """Verify packaged RAG index integrity, chunk count, and metadata."""
    if not index_path.exists():
        return {"healthy": False, "error": f"Index file missing: {index_path}"}
    with open(index_path, "rb") as f:
        art = pickle.load(f)
    docs = art.get("docs", [])
    return {
        "healthy": bool(docs and art.get("vectorizer") is not None and art.get("svd") is not None),
        "kb_version": art.get("kb_version"),
        "chunk_count": len(docs),
    }


def ingest_and_index(
    kb_path: Path = DEFAULT_KB_PATH,
    output_dir: Path = DEFAULT_INDEX_DIR,
    chunk_size: int = 350,
    overlap: int = 50,
) -> Dict[str, Any]:
    """Ingest, validate, deduplicate, chunk, index, evaluate, and package the RAG vector index."""
    raw_json = json.loads(Path(kb_path).read_text(encoding="utf-8"))
    kb = load_rag_kb(kb_path)
    docs, audit = validate_and_chunk_kb(
        kb, chunk_size=chunk_size, overlap=overlap, kb_provenance=raw_json.get("provenance")
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    mat = vectorizer.fit_transform([d["text"] for d in docs])
    n_comp = min(10, mat.shape[0] - 1, mat.shape[1] - 1)
    svd = TruncatedSVD(n_components=max(2, n_comp), random_state=42)
    doc_lsa = svd.fit_transform(mat)

    eval_metrics = evaluate_retrieval(docs, vectorizer, svd, doc_lsa)

    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "rag_index.v1.pkl"
    meta_path = output_dir / "rag_index.v1.meta.json"

    artifact = {
        "kb_version": kb.version,
        "docs": docs,
        "role_benchmarks": kb.role_benchmarks,
        "vectorizer": vectorizer,
        "svd": svd,
        "doc_lsa": doc_lsa,
    }
    with open(index_path, "wb") as f:
        pickle.dump(artifact, f)

    kb_hash = hashlib.sha256(Path(kb_path).read_bytes()).hexdigest()[:16]
    metadata = {
        "kb_version": kb.version,
        "indexed_at_utc": datetime.now(timezone.utc).isoformat(),
        "kb_sha256_prefix": kb_hash,
        "chunk_count": len(docs),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "ingestion_audit": audit,
        "retrieval_metrics": eval_metrics,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest, validate, chunk, and index ATSEval RAG KB.")
    parser.add_argument("--kb", type=Path, default=DEFAULT_KB_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--chunk-size", type=int, default=350)
    parser.add_argument("--overlap", type=int, default=50)
    args = parser.parse_args(argv)
    meta = ingest_and_index(kb_path=args.kb, output_dir=args.output_dir, chunk_size=args.chunk_size, overlap=args.overlap)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
