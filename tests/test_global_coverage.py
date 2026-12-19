import json

from fastapi.testclient import TestClient

import cli
from ats_api.main import app
from ats_api.schemas import AnalyzeResponse
from ats_api.services.analysis import analyze


def test_german_resume_multilingual_headers_dates_and_diacritics():
    de_resume = """
Lukas Müller
lukas.mueller@example.de | +49 170 1234567 | München, Deutschland

ZUSAMMENFASSUNG
Softwareentwickler mit Erfahrung in Python, FastAPI und PostgreSQL für verteilte Systeme.

BERUFSERFAHRUNG
Backend-Entwickler, TechGmbH (März 2022 - Heute)
• Entwickelte REST API Microservices in Python und FastAPI, wodurch die Latenz um 35% für 20.000+ Nutzer sank.

FÄHIGKEITEN
Python, FastAPI, PostgreSQL, Docker, Linux, Git

AUSBILDUNG
Master of Science in Informatik, TU München (2018 - 2021)
"""
    res = analyze(de_resume)
    assert res["mode"] == "resume_only"
    assert res["locale_status"]["language"] == "de"
    assert res["locale_status"]["status"] == "supported"
    assert "experience" in res["structure_audit"]["detected_sections"]
    assert "skills" in res["structure_audit"]["detected_sections"]
    assert "education" in res["structure_audit"]["detected_sections"]
    assert res["inferred_profile"]["estimated_years_experience"] is not None
    assert "München, Deutschland" in res["extracted_entities"].get("GPE", [])
    AnalyzeResponse(**res)


def test_unsupported_locale_reports_limitation_safely():
    ja_resume = """
田中 太郎
taro@example.jp | +81 90 1234 5678

SUMMARY
Backend Software Engineer building scalable Python FastAPI microservices and PostgreSQL databases for 50k+ daily users.

EXPERIENCE
Software Engineer, TokyoTech (Jan 2022 - Present)
• Engineered Python and Docker services, reducing latency by 30% across 5 microservices.

SKILLS
Python, FastAPI, PostgreSQL, Docker, AWS, Git

EDUCATION
B.Sc in Computer Science (2017 - 2021)
"""
    res = analyze(ja_resume, locale="ja")
    assert res["locale_status"]["language"] == "ja"
    assert res["locale_status"]["status"] == "unsupported"
    assert res["locale_status"]["limitation"] is not None
    assert any("not in configured locale packs" in l for l in res["limitations"])
    AnalyzeResponse(**res)


def test_unknown_target_role_preserved_verbatim_in_api_and_cli(capsys):
    resume = """
Elena Vance
elena@example.com | +1-555-321-7654

SUMMARY
Robotics engineer building autonomous perception pipelines with C++ and ROS2.

EXPERIENCE
Perception Engineer, RoboLab (Jan 2022 - Present)
• Implemented ROS2 LiDAR fusion nodes in C++ and Python, reducing frame latency by 28% across 4 vehicles.

SKILLS
C++, Python, Linux, Docker, Git

EDUCATION
M.Sc in Robotics (2019 - 2021)
"""
    unknown_role = "Quantum Robotics Engineer"
    jd = "Required: C++, Python, ROS2, IsaacSim. Preferred: Linux."

    with TestClient(app) as client:
        api_resp = client.post(
            "/api/v1/ats/analyze",
            json={
                "resume_text": resume,
                "target_role": unknown_role,
                "job_description": jd,
                "locale": "en",
                "region": "US",
            },
        )
    assert api_resp.status_code == 200
    api_data = api_resp.json()
    assert api_data["inferred_profile"]["supplied_target_role"] == unknown_role
    assert api_data["inferred_profile"]["likely_role"] is None  # not force-mapped
    assert any(unknown_role in l for l in api_data["limitations"])
    assert "ROS2" in api_data["job_alignment"]["required_matched"]
    AnalyzeResponse(**api_data)

    rc = cli.main(["--text", resume, "--role", unknown_role, "--jd", jd, "--locale", "en", "--region", "US", "--json"])
    assert rc == 0
    cli_data = json.loads(capsys.readouterr().out)
    assert api_data["overall_score"] == cli_data["overall_score"]
    assert api_data["inferred_profile"]["supplied_target_role"] == cli_data["inferred_profile"]["supplied_target_role"]
