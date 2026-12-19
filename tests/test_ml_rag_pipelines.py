import json

import pytest

from ats_api.ml.evaluate import run_benchmark
from ats_api.ml.train import train_and_evaluate, validate_dataset
from ats_api.rag.ingest import check_index_health, chunk_text, ingest_and_index, validate_and_chunk_kb
from ats_api.services.config_loader import CONFIG_DIR, RAGKnowledgeBase
from ats_api.services.profile import MLRoleClassifier
from ats_api.services.rag import CuratedRAGRetriever


def test_ml_dataset_validation_and_training_pipeline(tmp_path):
    bad_records, warnings = validate_dataset([{"text": "Python dev", "role": "Backend Software Engineer"}, {"bad": 1}])
    assert len(bad_records) == 1
    assert len(warnings) == 1

    with pytest.raises(ValueError):
        validate_dataset([{"text": "", "role": ""}])

    meta = train_and_evaluate(output_dir=tmp_path)
    assert (tmp_path / "role_classifier.v1.pkl").exists()
    assert (tmp_path / "role_classifier.v1.meta.json").exists()
    assert meta["metrics"]["eval_samples"] > 0

    # Load packaged artifact and run inference
    clf = MLRoleClassifier(artifact_path=tmp_path / "role_classifier.v1.pkl")
    role, conf = clf.infer_role(
        "Backend Software Engineer with experience building Python FastAPI microservices PostgreSQL databases Docker containers and scalable REST API services",
        {"SKILL": ["Python", "FastAPI", "PostgreSQL", "Docker", "REST API"]},
    )
    assert role == "Backend Software Engineer"
    assert conf > 0.3

    # Fallback when artifact path does not exist
    fallback_clf = MLRoleClassifier(artifact_path=tmp_path / "missing.pkl")
    assert fallback_clf.model_version.startswith("dynamic-")


def test_rag_ingestion_chunking_indexing_and_evaluation(tmp_path):
    long_text = "word " * 120
    chunks = chunk_text(long_text, chunk_size=150, overlap=30)
    assert len(chunks) >= 3

    meta = ingest_and_index(kb_path=CONFIG_DIR / "rag_kb.v1.json", output_dir=tmp_path)
    assert (tmp_path / "rag_index.v1.pkl").exists()
    assert (tmp_path / "rag_index.v1.meta.json").exists()
    assert meta["chunk_count"] >= 10
    assert meta["retrieval_metrics"]["recall_at_3"] >= 0.75

    retriever = CuratedRAGRetriever(index_path=tmp_path / "rag_index.v1.pkl")
    hits = retriever.retrieve("quantified achievements percentages", top_k=2)
    assert len(hits) >= 1
    assert hits[0]["source_id"].startswith("KB-v1.0/")

    health = check_index_health(tmp_path / "rag_index.v1.pkl")
    assert health["healthy"] is True
    assert health["chunk_count"] >= 10


def test_rag_ingestion_rejects_unlicensed_malformed_and_duplicates():
    kb = RAGKnowledgeBase(
        version="KB-test",
        role_benchmarks={},
        playbook_docs=[
            {
                "source_id": "ok-1",
                "title": "Valid",
                "category": "impact",
                "role": "general",
                "text": "Quantify latency improvements in milliseconds.",
                "license": "MIT",
            },
            {
                "source_id": "dup-1",
                "title": "Duplicate",
                "category": "impact",
                "role": "general",
                "text": "Quantify latency improvements in milliseconds.",
                "license": "MIT",
            },
            {
                "source_id": "bad-lic",
                "title": "Unlicensed",
                "category": "impact",
                "role": "general",
                "text": "Proprietary content.",
                "license": "Proprietary-All-Rights",
            },
            {
                "source_id": "bad-malformed",
                "title": "",
                "category": "impact",
                "role": "general",
                "text": "",
            },
        ],
    )
    docs, audit = validate_and_chunk_kb(kb)
    assert audit["accepted_chunks"] == 1
    assert audit["duplicate_count"] == 1
    assert audit["rejected_count"] == 2
    assert any("unapproved" in r for r in audit["rejected_reasons"])


def test_release_gate_evaluation_passes():
    report = run_benchmark()
    assert report["release_gate"]["passed"] is True
    assert report["gold_set_eval"]["ledger_reconciliation_pass_rate"] == 1.0
    assert report["gold_set_eval"]["sample_size"] >= 8

