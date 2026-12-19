from decimal import Decimal

from ats_api.schemas import AnalyzeResponse
from ats_api.services.analysis import analyze
from ats_api.services.config_loader import (
    get_default_domain_taxonomy,
    get_default_scoring_config,
    load_domain_taxonomy,
    load_rag_kb,
)
from ats_api.services.entities import extract_entities
from ats_api.services.profile import MLRoleClassifier, analyze_experience_timeline
from ats_api.services.text_cleaner import clean_ocr_text

SAMPLE_RESUME = """
Jane Doe
jane.doe@example.com | +1-555-123-4567 | https://linkedin.com/in/janedoe | https://github.com/janedoe

SUMMARY
Backend Software Engineer with 3+ years of experience building scalable REST APIs and microservices.

EXPERIENCE
Senior Backend Engineer, Acme Tech (Jan 2022 - Present)
• Architected FastAPI microservices in Python and PostgreSQL, reducing p95 latency by 35% for 50k+ daily users.
• Deployed Docker containers on AWS and automated CI/CD pipelines.
• Worked on legacy SQL queries.

PROJECTS
• Built an open-source RAG document indexer using Python, Docker, and Redis.

SKILLS
Python, FastAPI, PostgreSQL, Docker, AWS, REST API, SQL, Git

EDUCATION
B.Tech in Computer Science, Example Institute of Technology (2017 - 2021)
"""


class _FakeEnt:
    def __init__(self, text: str, label: str):
        self.text = text
        self.label_ = label


class _FakeDoc:
    def __init__(self, ents):
        self.ents = ents


def test_ocr_cleanup_preserves_technical_tokens_and_detects_artifacts():
    raw = (
        "Experi-\nence in C++, C#, .NET, Node.js, CI/CD, SQL\n"
        "Contact: dev@example.com https://github.com/dev\n"
        "Python    2021 - 2023\n"
        "Docker    2022 - 2024\n"
        "a\n"
    )
    cleaned, stats = clean_ocr_text(raw)
    assert "Experience" in cleaned
    for token in ("C++", "C#", ".NET", "Node.js", "CI/CD", "SQL", "dev@example.com", "https://github.com/dev"):
        assert token in cleaned
    assert any("hyphenated" in i.lower() for i in stats["issues"])
    assert any("multi-column" in i.lower() for i in stats["issues"])
    assert any("short" in i.lower() for i in stats["issues"])


def test_entity_extraction_with_spacy_mock_and_fallback():
    fake_nlp = lambda _txt: _FakeDoc([_FakeEnt("Acme Corp", "COMPANIES_WORKED_AT"), _FakeEnt("postgres", "SKILLS")])
    entities, contact = extract_entities("Python PostgreSQL", SAMPLE_RESUME, nlp=fake_nlp)
    assert "Acme Corp" in entities["ORG"]
    assert entities["SKILL"].count("PostgreSQL") == 1
    assert contact["email"] == "jane.doe@example.com"
    assert contact["linkedin"] == "https://linkedin.com/in/janedoe"
    assert contact["github"] == "https://github.com/janedoe"

    fallback_entities, _ = extract_entities("Python Docker", "Python Docker dev@x.com", nlp=None)
    assert "Python" in fallback_entities["SKILL"]
    assert "dev@x.com" in fallback_entities["EMAIL"]


def test_profile_and_overlapping_experience_inference():
    weak = analyze("Hello world short text that is not a resume at all")
    assert weak["mode"] == "rejected"
    assert weak["overall_score"] is None

    tl = analyze_experience_timeline("Jan 2020 - Jan 2022\nJun 2021 - Jan 2023", "")
    assert tl["estimated_years_experience"] == 3.0


def test_keyword_weighting_diminishing_returns_and_stuffing():
    stuffed = SAMPLE_RESUME + ("\nPython " * 10)
    result = analyze(stuffed)
    kw_map = {k["keyword"]: k for k in result["weighted_keywords"]}
    assert kw_map["Python"]["frequency"] >= 10
    assert kw_map["Python"]["stuffing_flag"] is True
    assert "skills" in kw_map["Python"]["sections_found"]
    assert "experience" in kw_map["Python"]["sections_found"]
    assert any("stuffing" in d.lower() for d in result["score_ledger"]["skill_depth"]["deductions_or_bonuses"])


def test_seven_axis_ledger_decimal_reconciliation_and_jd_mode():
    res_only = analyze(SAMPLE_RESUME)
    assert res_only["mode"] == "resume_only"
    assert len(res_only["score_ledger"]) == 7
    weight_sum = sum(Decimal(str(v["weight"])) for v in res_only["score_ledger"].values())
    assert weight_sum == Decimal("1.00")
    pts_sum = sum(Decimal(str(v["weighted_points"])) for v in res_only["score_ledger"].values())
    assert abs(float(pts_sum) - res_only["overall_score"]) <= 0.02
    assert res_only["projected_score"] >= res_only["overall_score"]
    assert res_only["projected_score"] <= 100.0
    AnalyzeResponse(**res_only)

    jd_res = analyze(
        SAMPLE_RESUME,
        job_description="Required: Python, FastAPI, Kubernetes. Preferred: Terraform.",
    )
    assert jd_res["mode"] == "job_description"
    assert jd_res["job_alignment"] is not None
    assert "Python" in jd_res["job_alignment"]["required_matched"]
    missing_kws = {m["keyword"] for m in jd_res["job_alignment"]["missing_requirements"]}
    assert "Kubernetes" in missing_kws
    AnalyzeResponse(**jd_res)


def test_unseen_skill_and_role_added_via_config_without_code_changes(tmp_path):
    import json

    base_tax = get_default_domain_taxonomy()
    custom_tax_data = {
        "version": "2.0.0-test",
        "skills_by_category": {
            **base_tax.skills_by_category,
            "hard_skill": base_tax.skills_by_category["hard_skill"] + ["ZetaLang"],
        },
        "aliases": {**base_tax.aliases, "zetalang": ["zl"]},
        "role_anchors": {
            **base_tax.role_anchors,
            "Quantum Pipeline Architect": "Quantum Pipeline Architect ZetaLang QubitFlow CryoSim quantum compiler",
        },
        "section_vocabularies": base_tax.section_vocabularies,
        "action_verbs": base_tax.action_verbs,
    }
    tax_path = tmp_path / "taxonomy.v2.json"
    tax_path.write_text(json.dumps(custom_tax_data), encoding="utf-8")

    custom_kb_data = {
        "version": "KB-v2.0-test",
        "role_benchmarks": {
            "Quantum Pipeline Architect": {
                "source_id": "KB-v2.0-test/role-quantum",
                "title": "Quantum Pipeline Architect Benchmark",
                "core_skills": ["ZetaLang", "QubitFlow"],
                "bonus_skills": ["CryoSim"],
                "guidance": "Quantify qubit fidelity and circuit compilation speedups.",
            }
        },
        "playbook_docs": [
            {
                "source_id": "KB-v2.0-test/impact",
                "category": "impact",
                "title": "Quantum Impact",
                "role": "general",
                "text": "Quantify circuit depth and error-rate reductions.",
            }
        ],
    }
    kb_path = tmp_path / "rag_kb.v2.json"
    kb_path.write_text(json.dumps(custom_kb_data), encoding="utf-8")

    loaded_tax = load_domain_taxonomy(tax_path)
    loaded_kb = load_rag_kb(kb_path)
    custom_classifier = MLRoleClassifier(taxonomy=loaded_tax)

    resume = (
        "SUMMARY\nQuantum Pipeline Architect building compilers in ZetaLang and DuckDB.\n"
        "EXPERIENCE\nQuantum Pipeline Architect (Jan 2023 - Present)\n"
        "• Engineered ZetaLang compiler passes, reducing circuit depth by 25%.\n"
        "SKILLS\nZetaLang, DuckDB"
    )
    result = analyze(
        resume,
        taxonomy=loaded_tax,
        rag_kb=loaded_kb,
        role_classifier=custom_classifier,
    )
    assert result["inferred_profile"]["likely_role"] == "Quantum Pipeline Architect"
    assert "ZetaLang" in result["extracted_entities"]["SKILL"]
    assert "DuckDB" in result["extracted_entities"]["CANDIDATE_TERM"]
    kw_names = {k["keyword"] for k in result["weighted_keywords"]}
    assert "ZetaLang" in kw_names
    assert "DuckDB" not in kw_names
    assert result["versions"]["rag_kb_version"] == "KB-v2.0-test"


def test_backend_intern_resume_phone_metrics_ocr_splits_and_subtoken_dedup():
    intern_resume = """
ARJUN MENON
arjun.menon@example.com | +91 98765 43210 | https://linkedin.com/in/arjunmenon | https://github.com/arjunmenon

ABOUT ME
Backend Intern building full-stack micro- services and real-time Solu- tions in Python and Node.js.

EXPERIENCE
Backend Engineering Intern, Acme Corp (May 2024 - Aug 2024)
• Reduced API latency from 4.8s to 1.2s for 12,000+ daily requests using FastAPI and Redis.
• Automated CI/CD workflows across 3 repositories with Docker and REST API endpoints.

SKILLS
Python, FastAPI, Node.js, Redis, Docker, CI/CD, REST API

EDUCATION
B.Tech in Computer Science, ABC Institute (2021 - 2025)
CGPA: 8.9
"""
    result = analyze(intern_resume)
    entities = result["extracted_entities"]

    assert "+91 98765 43210" in entities["PHONE"]
    assert "phone" not in result["contact_findings"]["not_found"]
    assert "ME" not in entities.get("DEGREE", [])
    assert any("b.tech" in d.lower() for d in entities.get("DEGREE", []))

    cand_terms = set(entities.get("CANDIDATE_TERM", []))
    for noise in ("ARJUN", "MENON", "ABOUT", "ME", "ABC", "CGPA", "LinkedIn", "GitHub"):
        assert noise not in cand_terms

    kw_names = {k["keyword"] for k in result["weighted_keywords"]}
    assert "REST API" in kw_names
    assert "REST" not in kw_names
    assert "Node.js" in kw_names
    assert "JavaScript" not in kw_names
    assert "GitHub" not in kw_names

    cleaned_sample, _ = clean_ocr_text(intern_resume)
    assert "full-stack" in cleaned_sample
    assert "real-time" in cleaned_sample
    assert "microservices" in cleaned_sample
    assert any("micro- services" in i or "Solu- tions" in i for i in result["parsing_issues"])

    assert result["impact_analysis"]["quantified_bullets_count"] == 2
    assert not any(s["category"] == "impact_execution" and "lacking metrics" in s["next_step"].lower() for s in result["suggestions"])

    contrib_sum = sum(k["score_contribution"] for k in result["weighted_keywords"])
    assert abs(contrib_sum - result["score_ledger"]["skill_depth"]["score"]) <= 0.5
    assert result["inferred_profile"]["estimated_years_experience"] is not None
    assert result["inferred_profile"]["estimated_years_experience"] <= 1.0


def test_roast_resume_calibrated_low_scores_and_clean_entities():
    roast_resume = """
KARTHIK SHARMA
karthik.sharma@example.com | +91 98765 43210

ABOUT ME
Fresher / Trainee looking for a good opportunity at ABC Corp.

WORK EXPERIENCE
• Worked on college website using HTML and CSS.
• Responsible for database tasks in MySQL.
• Helped team with MS Word, Excel, and PowerPoint reports.

SKILLS
C, HTML, CSS, MySQL, Excel, Communication, Teamwork, Leadership

EDUCATION
B.Tech in Computer Science, XYZ College (2021 - 2025)
CGPA: 7.2

DECLARATION
I hereby declare that the above information is true.
"""
    result = analyze(roast_resume)
    entities = result["extracted_entities"]
    cand_terms = set(entities.get("CANDIDATE_TERM", []))
    kw_names = {k["keyword"] for k in result["weighted_keywords"]}
    for noise in ("KARTHIK", "SHARMA", "ABOUT", "ME", "WORK", "DECLARATION", "ABC", "XYZ", "MS", "CI", "CD", "CGPA"):
        assert noise not in cand_terms
        assert noise not in kw_names
    assert "ME" not in entities.get("DEGREE", [])
    assert result["inferred_profile"]["estimated_years_experience"] is None
    assert result["score_ledger"]["skill_depth"]["score"] < 50.0
    assert result["score_ledger"]["impact_execution"]["score"] < 20.0
    assert result["overall_score"] < 55.0


def test_all_engineering_role_families_supported():
    family_samples = [
        (
            "Backend Software Engineer",
            "dev@example.com\nSUMMARY\nBackend Software Engineer with experience building scalable services.\nEXPERIENCE\nDesigned Python FastAPI REST API microservices and PostgreSQL schemas deployed with Docker on AWS.\nEDUCATION\nB.Tech in Computer Science (2018 - 2022)",
        ),
        (
            "Frontend Developer",
            "dev@example.com\nSUMMARY\nFrontend Developer specializing in modern web user interfaces.\nEXPERIENCE\nBuilt responsive React TypeScript Next.js applications styled with Tailwind CSS and state managed via Redux.\nEDUCATION\nB.Tech in Computer Science (2018 - 2022)",
        ),
        (
            "Data Scientist / ML Engineer",
            "dev@example.com\nSUMMARY\nData Scientist and ML Engineer focused on predictive modeling.\nEXPERIENCE\nTrained PyTorch TensorFlow Scikit-learn NLP and Deep Learning models for production inference.\nEDUCATION\nB.Tech in Computer Science (2018 - 2022)",
        ),
        (
            "DevOps / Cloud Engineer",
            "dev@example.com\nSUMMARY\nDevOps Cloud Engineer automating cloud infrastructure and delivery.\nEXPERIENCE\nManaged AWS Kubernetes Docker Terraform Ansible CI/CD and Linux deployment pipelines.\nEDUCATION\nB.Tech in Computer Science (2018 - 2022)",
        ),
        (
            "Security Engineer",
            "dev@example.com\nSUMMARY\nSecurity Engineer focused on application and infrastructure security.\nEXPERIENCE\nConducted Penetration Testing Network Security Cybersecurity OAuth JWT audits and vulnerability assessments.\nEDUCATION\nB.Tech in Computer Science (2018 - 2022)",
        ),
        (
            "QA / Automation Engineer",
            "dev@example.com\nSUMMARY\nQA Automation Engineer ensuring software quality across releases.\nEXPERIENCE\nBuilt Selenium Cypress Playwright PyTest and REST API Test Automation suites integrated with CI/CD.\nEDUCATION\nB.Tech in Computer Science (2018 - 2022)",
        ),
        (
            "Systems Engineer",
            "dev@example.com\nSUMMARY\nSystems Engineer building high-throughput low-latency software.\nEXPERIENCE\nEngineered C++ Rust Linux Distributed Systems and gRPC networking components for core infrastructure.\nEDUCATION\nB.Tech in Computer Science (2018 - 2022)",
        ),
    ]
    for expected_role, text in family_samples:
        res = analyze(text)
        assert res["inferred_profile"]["likely_role"] == expected_role


def test_section_quality_vs_presence_year_only_precision_and_project_metrics():
    stub_resume = """
dev@example.com
SUMMARY
N/A
EXPERIENCE
Engineer (2021 - 2023)
• Worked on internal systems.
PROJECTS
• Built ML classifier achieving 0.91 F1 across 15,000+ records using Python and Scikit-learn pipelines.
SKILLS
Python, Scikit-learn, SQL, Git, Docker, Linux
EDUCATION
B.Tech
"""
    res = analyze(stub_resume)
    # Stub sections (< 6 words) must not earn a perfect structure score
    assert res["score_ledger"]["structure_timeline"]["score"] < 80.0
    assert any("clear section headings" in d.lower() or "summary" in d.lower() or "stub" in d.lower() for d in res["score_ledger"]["structure_timeline"]["deductions_or_bonuses"])
    # Year-only employment range flagged as approximate
    assert res["structure_audit"]["timeline_checks"]["ambiguous_or_approximate"] is True
    assert "approximate" in res["inferred_profile"]["experience_derivation"].lower()
    # Project metrics (0.91 F1, 15,000+) detected
    assert res["impact_analysis"]["quantified_bullets_count"] >= 1


def test_items_unit_version_exclusion_header_location_and_deductions():
    resume = """
Alex Rivera
Bengaluru, Karnataka | alex@example.com

SUMMARY
Full-Stack Engineer building Python 3.12 and v2.0.1 React services.

EXPERIENCE
Software Engineer, Acme (Jan 2023 - Present)
• Processed 500 items in 12 minutes using Python and FastAPI.
• Worked on legacy React components.

SKILLS
Python, FastAPI, React, TypeScript, Docker, Kubernetes, Redis, AWS, PostgreSQL, Linux
"""
    # Even if spaCy tags 'B.Tech' as LOCATION in body, it must NOT appear in GPE
    fake_nlp = lambda _txt: _FakeDoc([_FakeEnt("B.Tech", "LOCATION"), _FakeEnt("Bengaluru, Karnataka", "LOCATION")])
    res = analyze(resume, nlp=fake_nlp)

    # Location from header only; B.Tech excluded
    assert "Bengaluru, Karnataka" in res["extracted_entities"].get("GPE", [])
    assert "B.Tech" not in res["extracted_entities"].get("GPE", [])

    # 500 items in 12 minutes counted; Python 3.12 and v2.0.1 ignored
    assert res["impact_analysis"]["quantified_bullets_count"] == 1

    # Role weight is 0.00 in resume_only mode; top_roles and Full-Stack Engineer recognized
    assert res["score_ledger"]["role_alignment"]["weight"] == 0.0
    assert res["score_ledger"]["role_alignment"]["weighted_points"] == 0.0
    assert res["inferred_profile"]["likely_role"] == "Full-Stack Engineer"
    assert len(res["inferred_profile"]["top_roles"]) >= 1

    # Uncorroborated skills show count when > 6
    assert any("+" in obs and "more" in obs for obs in res["evidence_consistency"]["observations"])

    # Every dimension < 100 has explicit deduction explanations
    for dim, entry in res["score_ledger"].items():
        if dim != "role_alignment" and entry["score"] < 100.0:
            assert len(entry["deductions_or_bonuses"]) >= 1

    # Weak bullet rewrite uses actual bullet text and placeholder without inventing numbers
    weak_sugs = [s for s in res["suggestions"] if s["example_rewrite"] and "Worked on legacy React components" in s["example_rewrite"]]
    assert len(weak_sugs) >= 1
    assert "[add verified metric if available]" in weak_sugs[0]["example_rewrite"] or "[add verified result if available]" in weak_sugs[0]["example_rewrite"]


