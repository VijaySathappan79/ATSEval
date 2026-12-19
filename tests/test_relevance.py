from decimal import Decimal

from ats_api.schemas import AnalyzeResponse
from ats_api.services.analysis import analyze


def test_well_connected_resume_strong_relevance():
    resume = """
Alex Chen
alex@example.com | +1-555-222-3333

SUMMARY
Backend Engineering specialist focused on distributed APIs and databases.

INTERESTS
Backend Engineering, Machine Learning

EXPERIENCE
Backend Engineer, CloudCo (Jan 2023 - Present)
• Engineered FastAPI REST API microservices in Python and PostgreSQL, reducing latency by 35%.
• Trained PyTorch NLP classification models achieving 0.91 F1 across 20,000+ tickets.

PROJECTS
• Built an open-source RAG retrieval service in Python, Docker, and PostgreSQL for 5,000+ documents.

SKILLS
Python, FastAPI, PostgreSQL, PyTorch, NLP, Docker, Git
"""
    res = analyze(resume)
    rel = res["evidence_consistency"]["relevance_analysis"]
    assert rel["interests_stated"] is True
    assert rel["relevance_score_out_of_10"] >= 7.5
    details = {d["canonical_area"]: d for d in rel["interest_details"]}
    assert details["Backend Engineering"]["status"] == "Strong"
    assert "projects" in details["Backend Engineering"]["evidence_sections"]
    assert "experience" in details["Backend Engineering"]["evidence_sections"]
    assert len(details["Backend Engineering"]["supporting_outcomes"]) >= 1
    assert "Git" not in rel["skills_with_no_evidence"]  # general tools excluded

    # Ledger reconciles
    pts_sum = sum(Decimal(str(v["weighted_points"])) for v in res["score_ledger"].values())
    assert abs(float(pts_sum) - res["overall_score"]) <= 0.02
    AnalyzeResponse(**res)


def test_disconnected_resume_unsupported_interest_and_unlinked_items():
    resume = """
Sam Patel
sam@example.com | +1-555-444-5555

SUMMARY
Motivated software engineering candidate interested in Cybersecurity and Penetration Testing for enterprise cloud platforms and distributed applications.

PROJECTS
• Built a static personal blog using HTML and CSS with custom responsive styling.

SKILLS
HTML, CSS, Kubernetes, Terraform, Docker, Git
"""
    res = analyze(resume)
    rel = res["evidence_consistency"]["relevance_analysis"]
    assert rel["interests_stated"] is True
    assert rel["relevance_score_out_of_10"] < 4.0
    details = {d["canonical_area"]: d for d in rel["interest_details"]}
    assert details["Cybersecurity"]["status"] == "None"
    assert "Kubernetes" in rel["skills_with_no_evidence"]
    assert "Terraform" in rel["skills_with_no_evidence"]
    assert len(rel["unlinked_projects"]) >= 1
    assert len(rel["top_three_fixes"]) >= 1


def test_early_career_project_only_interest_support():
    resume = """
Maya Lin
maya@example.com | +1-555-666-7777

AREAS OF INTEREST
Machine Learning

PROJECTS
• Built a Scikit-learn and Pandas churn predictor achieving 89% accuracy on 10,000+ rows.

SKILLS
Python, Scikit-learn, Pandas

EDUCATION
B.Tech in Computer Science (2021 - 2025)
"""
    res = analyze(resume)
    rel = res["evidence_consistency"]["relevance_analysis"]
    details = {d["canonical_area"]: d for d in rel["interest_details"]}
    assert details["Machine Learning & AI"]["status"] == "Strong"
    assert "projects" in details["Machine Learning & AI"]["evidence_sections"]
    assert len(details["Machine Learning & AI"]["supporting_outcomes"]) >= 1


def test_no_stated_interests_abstains_and_scales_skill_usage():
    resume = """
Jordan Lee
jordan@example.com | +1-555-888-9999

EXPERIENCE
Software Engineer, DevCorp (Jan 2022 - Present)
• Built FastAPI microservices in Python and PostgreSQL serving 15k+ users.

SKILLS
Python, FastAPI, PostgreSQL, Docker, Kubernetes, Git

EDUCATION
B.Tech in Computer Science (2018 - 2022)
"""
    res = analyze(resume)
    rel = res["evidence_consistency"]["relevance_analysis"]
    assert rel["interests_stated"] is False
    assert rel["status"] == "not_stated"
    assert "No areas of interest explicitly stated" in rel["note"]
    assert rel["interest_details"] == []
    assert 0.0 <= rel["relevance_score_out_of_10"] <= 10.0
    assert "Docker" in rel["skills_with_no_evidence"]


def test_duplicate_mentions_do_not_inflate_relevance():
    base = """
Taylor Kim
taylor@example.com | +1-555-999-0000

INTERESTS
Backend Engineering

PROJECTS
• Built a Python API endpoint for internal service monitoring and automated health checks across staging clusters.

SKILLS
Python, SQL, FastAPI, Docker

EDUCATION
B.Tech in Computer Science (2019 - 2023)
"""
    repeated = base.replace("Built a Python API endpoint", "Built a Python Python Python Python API endpoint")
    r1 = analyze(base)["evidence_consistency"]["relevance_analysis"]["relevance_score_out_of_10"]
    r2 = analyze(repeated)["evidence_consistency"]["relevance_analysis"]["relevance_score_out_of_10"]
    assert r1 == r2


def test_riley_and_jordan_regression_cases_and_api_cli_parity(capsys):
    import json
    from fastapi.testclient import TestClient
    import cli
    from ats_api.main import app

    riley_resume = """
Riley Morgan
riley@example.com | +1-555-111-2222

SUMMARY
Software engineer interested in backend reliability and resilient distributed services.

PROJECTS
• Built a job queue worker in Python with exponential retry-handling, reducing processing failures by 38%.

SKILLS
Python, Docker, SQL

EDUCATION
B.Tech in Computer Science (2020 - 2024)
"""
    riley = analyze(riley_resume)
    rel_r = riley["evidence_consistency"]["relevance_analysis"]
    # 1. Inline interest in summary detected without Interests heading & linked to retry-handling + 38% failure reduction
    assert len(rel_r["interest_details"]) == 1
    riley_int = rel_r["interest_details"][0]
    assert riley_int["source_section"] == "summary"
    assert riley_int["source_type"] == "explicit"
    assert riley_int["status"] in {"Strong", "Partial"}
    assert len(riley_int["supporting_projects"]) == 1
    assert len(riley_int["supporting_outcomes"]) == 1
    assert len(riley_int["evidence_spans"]) >= 1
    # 2. Docker and SQL are listed_skills but NOT demonstrated_skills
    assert "Docker" in rel_r["listed_skills"] and "SQL" in rel_r["listed_skills"]
    assert "Docker" not in rel_r["demonstrated_skills"] and "SQL" not in rel_r["demonstrated_skills"]
    assert "Docker" in rel_r["skills_with_no_evidence"] and "SQL" in rel_r["skills_with_no_evidence"]
    # 6 & 7. Missing Interests heading, certifications, GitHub, portfolio, location, or concise length do NOT penalize contact or ocr_hygiene
    assert riley["score_ledger"]["contact_completeness"]["score"] == 100.0
    assert riley["score_ledger"]["ocr_hygiene"]["score"] == 100.0

    jordan_resume = """
Jordan Taylor
jordan@example.com | +1-555-333-4444

SUMMARY
Computer science graduate interested in machine learning for real-world applications.

PROJECTS
• Built a basic student-record CLI program in Python to store and search course grades.

SKILLS
Python

EDUCATION
B.Tech in Computer Science (2020 - 2024)
"""
    jordan = analyze(jordan_resume)
    rel_j = jordan["evidence_consistency"]["relevance_analysis"]
    # 3. Machine learning interest is NOT classified as a listed or demonstrated skill
    assert "Machine Learning" not in rel_j["listed_skills"]
    assert "Machine Learning" not in rel_j["demonstrated_skills"]
    assert "Machine Learning" not in {k["keyword"] for k in jordan["weighted_keywords"]}
    # 4 & 9. Python in student-record CLI does NOT support ML interest -> unsupported + low confidence
    jordan_int = rel_j["interest_details"][0]
    assert jordan_int["status"] == "None"
    assert jordan_int["confidence"] <= 0.3
    assert "supporting evidence not found" in jordan_int["gaps"][0].lower()

    # 10. API and CLI report the exact same scores on the same input
    with TestClient(app) as client:
        api_res = client.post("/api/v1/ats/analyze", json={"resume_text": riley_resume}).json()
    rc = cli.main(["--text", riley_resume, "--json"])
    assert rc == 0
    cli_res = json.loads(capsys.readouterr().out)
    assert api_res["overall_score"] == cli_res["overall_score"]
    assert (
        api_res["evidence_consistency"]["relevance_analysis"]["relevance_score_out_of_10"]
        == cli_res["evidence_consistency"]["relevance_analysis"]["relevance_score_out_of_10"]
    )


def test_work_unit_grouping_inferred_links_unmapped_and_invariants():
    resume = """
Morgan Reed
morgan@example.com | +1-555-777-8888

INTERESTS
distributed systems, Quantum Computing

PROJECTS
Order Service Platform
• Built Spring Boot microservices with unit tests and cloud deployment pipelines.
• Reduced API p99 latency by 40% across 10,000+ daily requests.

SKILLS
Java, Spring Boot, Unit Testing, AWS, Docker

EDUCATION
B.Tech in Computer Science (2019 - 2023)
"""
    res = analyze(resume)
    rel = res["evidence_consistency"]["relevance_analysis"]
    details = {d["interest"]: d for d in rel["interest_details"]}

    # 'distributed systems' does NOT also extract 'systems'
    assert "systems" not in details
    assert "distributed systems" in details
    # 'Quantum Computing' is 'Not mapped' and excluded from score
    assert details["Quantum Computing"]["status"] == "Not mapped"

    # Project bullets grouped under 'Order Service Platform' (not treated as separate projects)
    assert details["distributed systems"]["supporting_projects"] == ["Order Service Platform"]
    # Spring Boot implies Java (Inferred); 'cloud' does NOT prove AWS
    assert "Java" in rel["demonstrated_skills"]
    assert "AWS" in rel["skills_with_no_evidence"]
    assert "AWS" not in rel["demonstrated_skills"]

    # Invariants: no skill is both supported and unsupported; no Strong/Partial status lacks evidence
    assert set(rel["demonstrated_skills"]).isdisjoint(set(rel["skills_with_no_evidence"]))
    for d in rel["interest_details"]:
        if d["status"] in {"Strong", "Partial"}:
            assert d["supporting_projects"] or d["supporting_experience"] or d["supporting_skills"]


def test_priya_and_arun_comparability_and_employer_neutrality():
    priya = """
Priya Nair
priya@example.com | +91 98765 11111 | https://linkedin.com/in/priyanair | https://github.com/priyanair

SUMMARY
Backend Software Engineer interested in distributed systems and APIs.

EXPERIENCE
Senior Backend Engineer, Regional Startup (Jan 2021 - Present)
• Architected Python and FastAPI microservices handling 50k+ daily users with PostgreSQL and Redis.
• Reduced p95 API latency from 420ms to 110ms (74% improvement) and automated CI/CD with Docker and Kubernetes.

PROJECTS
Distributed Cache Engine
• Built a Go and Redis cache cluster serving 12,000+ RPS with 99.9% uptime.

SKILLS
Python, FastAPI, PostgreSQL, Redis, Docker, Kubernetes, CI/CD, Go, REST API

EDUCATION
B.Tech in Computer Science (2016 - 2020)
"""
    arun_services = """
Arun Kumar
arun@example.com | +91 98765 22222 | https://linkedin.com/in/arunkumar

SUMMARY
Software Engineer interested in backend engineering.

EXPERIENCE
Software Engineer, Global IT Services Ltd (Jan 2022 - Present)
• Developed Java and Spring Boot REST API services for enterprise billing, reducing batch failures by 30%.
• Built automated unit tests and PostgreSQL queries for 15+ client modules.

SKILLS
Java, Spring Boot, REST API, PostgreSQL, Unit Testing

EDUCATION
B.Tech in Information Technology (2018 - 2022)
"""
    arun_bigtech = arun_services.replace("Global IT Services Ltd", "FAANG MegaCorp")

    r_priya = analyze(priya)
    r_arun_svc = analyze(arun_services)
    r_arun_big = analyze(arun_bigtech)

    # Employer prestige must NOT affect scores
    assert r_arun_svc["overall_score"] == r_arun_big["overall_score"]
    # Arun still gets solid credit for demonstrated service engineering outcomes
    assert r_arun_svc["score_ledger"]["impact_execution"]["score"] >= 40.0
    # Priya ranks higher due to greater rubric-evidenced scope and technical depth
    assert r_priya["overall_score"] > r_arun_svc["overall_score"]


def test_unseen_interest_category_and_implied_skill_via_config(tmp_path):
    import json
    from ats_api.services.config_loader import get_default_interests_relevance_config, load_interests_relevance_config
    from ats_api.services.relevance import compute_relevance
    from ats_api.services.scoring import QUANTIFIED_RE, segment_sections
    from ats_api.services.config_loader import get_default_domain_taxonomy

    base = get_default_interests_relevance_config()
    custom_rel = {
        **base,
        "implied_skills": {**base["implied_skills"], "ROS2": ["C++"]},
        "areas_of_interest": {
            **base["areas_of_interest"],
            "Edge Robotics": {
                "header_aliases": ["edge robotics", "autonomous drones"],
                "related_skills": ["C++", "ROS2"],
                "related_tasks": ["slam", "lidar", "control loop"],
            },
        },
    }
    cfg_path = tmp_path / "interests_custom.json"
    cfg_path.write_text(json.dumps(custom_rel), encoding="utf-8")
    loaded_cfg = load_interests_relevance_config(cfg_path)

    tax = get_default_domain_taxonomy()
    text = (
        "INTERESTS\nEdge Robotics\n\n"
        "PROJECTS\nAutonomous Rover\n"
        "• Implemented ROS2 slam and control loop nodes in C++ at 100Hz.\n\n"
        "SKILLS\nC++"
    )
    secs, _, _, _, _, _, lp_secs = segment_sections(text, text, taxonomy=tax)
    rel = compute_relevance(
        line_preserved_text=text,
        section_texts=secs,
        weighted_keywords=[{"keyword": "C++", "category": "hard_skill", "sections_found": ["projects", "skills"]}],
        section_vocab=tax.section_vocabularies,
        quantified_re=QUANTIFIED_RE,
        relevance_cfg=loaded_cfg,
        line_preserved_sections=lp_secs,
    )
    details = {d["canonical_area"]: d for d in rel["interest_details"]}
    assert "Edge Robotics" in details
    assert details["Edge Robotics"]["status"] == "Strong"
    assert "C++" in details["Edge Robotics"]["supporting_skills"]



