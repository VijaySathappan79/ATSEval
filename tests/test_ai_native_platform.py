from fastapi.testclient import TestClient

from ats_api.main import app
from ats_api.services.ai_extraction import (
    ExtractedClaim,
    StructuredResumeExtraction,
    verify_extraction_against_text,
)
from ats_api.services.ai_providers import get_ai_provider, reset_ai_provider_cache
from ats_api.services.analysis import analyze
from ats_api.services.semantic_engine import get_semantic_engine


def test_zero_key_internal_ai_pipeline_end_to_end():
    resume = """
Maya Lin
maya.lin@example.com | +1 415 555 0192 | https://github.com/mayalin

Summary
Backend Engineer focused on distributed APIs and cloud infrastructure automation.

Skills
Python, FastAPI, PostgreSQL, Docker, Kubernetes

Experience
Software Engineer | Nimbus Labs | Jan 2022 - Present
- Worked on payment webhook ingestion services in FastAPI and PostgreSQL.
- Reduced p95 API latency by 38% across 4,000+ daily requests.

Education
B.S. Computer Science | 2018 - 2022
"""
    jd = "Seeking a Backend Engineer with REST API development, PostgreSQL, Docker, and Kubernetes experience."
    res = analyze(resume, job_description=jd)

    ai = res["ai_intelligence"]
    assert ai["provider_status"]["provider"] == "internal_semantic_engine"
    assert ai["provider_status"]["is_external"] is False
    assert ai["provider_status"]["fallback_active"] is False

    # Every verified skill claim has supporting_text grounded in resume
    ext = ai["structured_extraction"]
    assert len(ext["skills_demonstrated"]) >= 3
    for claim in ext["skills_demonstrated"]:
        assert claim["verification_status"] == "verified_in_text"
        assert claim["supporting_text"].strip() != ""

    # Semantic JD alignment & role matches populated
    sem = ai["semantic_analysis"]
    assert sem["jd_semantic_alignment"]["overall_semantic_similarity"] > 0.0
    assert len(sem["role_competency_matches"]) >= 1

    # AI guidance rewrites passive/unquantified bullet without fabricating numbers
    rewrites = ai["ai_guidance"]["bullet_rewrites"]
    assert len(rewrites) >= 1
    assert rewrites[0]["fabricated_facts"] is False
    assert "Worked on" not in rewrites[0]["improved_rewrite"]


def test_evidence_verifier_rejects_hallucinated_claims():
    resume = "Alex Doe\nalex@example.com\nSkills: Python, SQL\nExperience: Built ETL scripts."
    hallucinated = StructuredResumeExtraction(
        skills_demonstrated=[
            ExtractedClaim(
                value="Kubernetes",
                supporting_text="Managed 50-node Kubernetes cluster in production",
                source_section="experience",
                confidence=0.95,
                verification_status="verified_in_text",
            ),
            ExtractedClaim(
                value="Python",
                supporting_text="Skills: Python, SQL",
                source_section="skills",
                confidence=0.95,
                verification_status="verified_in_text",
            ),
        ]
    )
    verified = verify_extraction_against_text(hallucinated, resume)
    by_val = {c.value: c for c in verified.skills_demonstrated}
    assert by_val["Kubernetes"].verification_status == "unverified"
    assert by_val["Python"].verification_status == "verified_in_text"


def test_semantic_engine_contextual_competency_matching():
    engine = get_semantic_engine()
    backend_matches = engine.match_role_competencies(
        "Built REST API development services with FastAPI, PostgreSQL, and microservices.",
        top_k=3,
    )
    assert any("Backend" in m["role"] for m in backend_matches)

    data_matches = engine.match_role_competencies(
        "Designed ETL pipelines, data warehousing, and batch ingestion workflows.",
        top_k=3,
    )
    assert any("Data" in m["role"] for m in data_matches)


def test_external_provider_without_key_reports_explicit_fallback(monkeypatch):
    monkeypatch.setenv("ATS_LLM_PROVIDER", "gemini")
    monkeypatch.delenv("ATS_LLM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    reset_ai_provider_cache()
    try:
        provider = get_ai_provider()
        st = provider.status()
        assert st["provider"] == "gemini"
        assert st["available"] is False
        assert st["fallback_active"] is True

        with TestClient(app) as client:
            h = client.get("/health")
            assert h.status_code == 200
            body = h.json()
            assert body["ai_provider"]["provider"] == "gemini"
            assert body["ai_provider"]["fallback_active"] is True
    finally:
        monkeypatch.delenv("ATS_LLM_PROVIDER", raising=False)
        reset_ai_provider_cache()


def test_gemini_provider_with_mocked_http_uses_header_auth(monkeypatch):
    import ats_api.services.ai_providers as ap

    captured_headers = []

    def fake_post(url, payload, headers=None, timeout=10.0, max_retries=2):
        captured_headers.append((url, headers or {}))
        if "batchEmbedContents" in url:
            return {"embeddings": [{"values": [0.1, 0.2, 0.3]} for _ in payload["requests"]]}, None
        if "rewrite" in str(payload).lower() or "bullets" in str(payload).lower():
            return {"candidates": [{"content": {"parts": [{"text": '{"rewrites": [{"original_bullet": "Worked on APIs", "improved_rewrite": "Engineered APIs", "rationale": "Action verb", "fabricated_facts": false}]}'}]}}]}, None
        if "recommendations" in str(payload).lower() or "career_stage" in str(payload).lower():
            return {"candidates": [{"content": {"parts": [{"text": '{"recommendations": [{"area": "Impact", "recommendation": "Add metrics where available."}]}'}]}}]}, None
        return {"candidates": [{"content": {"parts": [{"text": '{"summary": "Synthesized RAG advice."}'}]}}]}, None

    monkeypatch.setattr(ap, "_post_json_with_retry", fake_post)
    gp = ap.GeminiProvider(api_key="test-key-header-only")
    assert gp.status()["available"] is True

    vecs, e_meta = gp.embed_texts(["Python backend"])
    assert e_meta["used_external_embeddings"] is True
    assert len(vecs) == 1

    rw, rw_meta = gp.rewrite_bullets(["Worked on APIs"], role_context="Backend Engineer")
    assert rw_meta["used_external_llm"] is True
    assert rw[0]["improved_rewrite"] == "Engineered APIs"

    recs, rec_meta = gp.generate_recommendations({"career_stage": "mid-level"})
    assert rec_meta["used_external_llm"] is True
    assert recs[0]["area"] == "Impact"

    # Key must be passed in x-goog-api-key header, never in URL
    assert all("test-key-header-only" not in u for u, _ in captured_headers)
    assert all(h.get("x-goog-api-key") == "test-key-header-only" for _, h in captured_headers)
