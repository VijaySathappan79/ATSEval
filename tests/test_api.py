from fastapi.testclient import TestClient

from ats_api.main import app
from ats_api.schemas import AnalyzeResponse


def test_post_analyze_resume_only_and_jd_modes():
    with TestClient(app) as client:
        res_only = client.post(
            "/api/v1/ats/analyze",
            json={
                "resume_text": (
                    "jane@example.com | +1-555-123-4567\n"
                    "SUMMARY\nBackend Software Engineer building scalable cloud services.\n"
                    "SKILLS\nPython, FastAPI, PostgreSQL, Docker, AWS.\n"
                    "EXPERIENCE\nSenior Backend Engineer, Acme Corp (Jan 2022 - Present)\n"
                    "• Built REST APIs and reduced latency by 30% for 10k+ users.\n"
                    "EDUCATION\nB.Tech in Computer Science (2017 - 2021)"
                ),
                "top_n_recommendations": 5,
            },
        )
        assert res_only.status_code == 200
        d1 = res_only.json()
        assert d1["mode"] == "resume_only"
        assert len(d1["score_ledger"]) == 7
        AnalyzeResponse(**d1)

        res_jd = client.post(
            "/api/v1/ats/analyze",
            json={
                "resume_text": (
                    "SUMMARY\nBackend Software Engineer.\n"
                    "SKILLS\nPython, FastAPI, PostgreSQL, Docker\n"
                    "EXPERIENCE\nBackend Engineer (Jan 2023 - Present)\n"
                    "• Built scalable REST APIs and microservices in Python for 10k+ users.\n"
                    "EDUCATION\nB.Tech in Computer Science (2018 - 2022)"
                ),
                "job_description": "Required: Python, FastAPI, Kubernetes.",
            },
        )
        assert res_jd.status_code == 200
        d2 = res_jd.json()
        assert d2["mode"] == "job_description"
        assert d2["job_alignment"] is not None
        AnalyzeResponse(**d2)


def test_rejects_extra_unknown_fields():
    with TestClient(app) as client:
        res_ocr = client.post(
            "/api/v1/ats/analyze",
            json={"ocr_text": "Python experience"},
        )
    assert res_ocr.status_code == 422


def test_health_endpoint_reports_status_and_fallbacks():
    with TestClient(app) as client:
        response = client.get("/health")
        head_health = client.head("/health")
        head_root = client.head("/")
    assert response.status_code == 200
    assert head_health.status_code == 200
    assert head_root.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded"}
    assert body["ml_classifier_ready"] is True
    assert body["rag_ready"] is True
    assert body["rag_kb_version"] == "KB-v1.0"
    assert "api_version" in body["versions"]
    assert "rubric_version" in body["versions"]
    assert "spacy_model_ready" in body


def test_openapi_docs_and_request_id_headers():
    with TestClient(app) as client:
        openapi = client.get("/openapi.json")
        docs = client.get("/docs")
        redoc = client.get("/redoc")
        health_custom_id = client.get("/health", headers={"X-Request-ID": "req-test-123"})

    assert openapi.status_code == 200
    spec = openapi.json()
    assert "/api/v1/ats/analyze" in spec["paths"]
    assert "/health" in spec["paths"]
    assert docs.status_code == 200
    assert redoc.status_code == 200
    assert health_custom_id.headers["X-Request-ID"] == "req-test-123"
    assert "X-Process-Time-Ms" in health_custom_id.headers


def test_privacy_safe_logging_never_logs_raw_resume_or_jd_text(caplog):
    secret_resume = "CONFIDENTIAL_RESUME_998877"
    secret_jd = "CONFIDENTIAL_JD_112233"
    with caplog.at_level("INFO"):
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/ats/analyze",
                json={
                    "resume_text": (
                        f"SUMMARY\n{secret_resume} Backend Software Engineer.\n"
                        "EXPERIENCE\nBackend Engineer (Jan 2023 - Present)\n"
                        "• Built REST APIs in Python and SQL for internal analytics.\n"
                        "SKILLS\nPython, SQL, Docker, Git\n"
                        "EDUCATION\nB.Tech in Computer Science (2018 - 2022)"
                    ),
                    "job_description": f"Required: Python {secret_jd}",
                },
            )
    assert response.status_code == 200
    for record in caplog.records:
        assert secret_resume not in record.getMessage()
        assert secret_jd not in record.getMessage()
