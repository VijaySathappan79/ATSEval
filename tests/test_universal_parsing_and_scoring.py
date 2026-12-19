from decimal import Decimal
from ats_api.services.analysis import analyze


def test_wrapped_lines_and_mern_stack_and_headline_interests():
    resume = """
Alex Rivera
Full-Stack Developer interested in Web Development & Distributed Systems
alex.rivera@example.com | +1-555-019-2834 | https://github.com/alexrivera

Technical Skills
Languages & Stack: MERN Stack, TypeScript, REST APIs, PostgreSQL

Work History
Backend Developer | CloudScale Inc | Jan 2023 - Present
- Built low-latency REST APIs using Node.js and Express,
  reducing p95 latency by 35% across 12 services.
- Automated deployment pipelines with Docker and GitHub Actions.

Projects
Realtime Task Board
Tech Stack: MERN Stack, Redis
- Implemented live state sync across 400+ concurrent clients
  using React and MongoDB change streams.

Education
B.S. in Computer Science, State University | 2019 - 2023
"""
    res = analyze(resume)
    assert res["resume_detection"]["is_resume"] is True

    # Headline interests detected
    rel = res["evidence_consistency"]["relevance_analysis"]
    interests = [item["interest"].lower() for item in rel["interest_details"]]
    assert any("web development" in i for i in interests)
    assert any("distributed systems" in i for i in interests)

    # MERN Stack -> MongoDB, Express, React, Node.js (Direct) + JavaScript (Inferred)
    kw_names = {k["keyword"].lower() for k in res["weighted_keywords"]}
    for tech in ("mongodb", "express", "react", "node.js"):
        assert tech in kw_names

    # Wrapped lines joined -> 2 experience bullets + 1 project bullet = 3 bullets total
    assert res["impact_analysis"]["bullet_quality"]["bullet_count"] == 3
    # 1 job + 1 project grouped cleanly (tech stack line must not become a separate project)
    all_supp_projects = {p for item in rel["interest_details"] for p in item["supporting_projects"]}
    all_supp_exp = {e for item in rel["interest_details"] for e in item["supporting_experience"]}
    assert all_supp_projects == {"Realtime Task Board"}
    assert all_supp_exp == {"Backend Developer | CloudScale Inc | Jan 2023 - Present"}

    # Projected score breakdown reconciles with overall & projected scores
    psb = res["projected_score_breakdown"]
    assert round(res["overall_score"] + psb["total_gain"], 2) == round(res["projected_score"], 2)


def test_fresher_without_experience_marks_impact_not_scored_and_rescales():
    resume = """
Samira Patel
samira.patel@example.com | +91 98765 43210 | linkedin.com/in/samirapatel

Summary
Computer science graduate interested in Backend Engineering and Cloud Infrastructure.

Skills
Python, SQL, FastAPI, Docker, Git

Education
B.Tech in Computer Science, Tech Institute | 2021 - 2025
CGPA: 8.6/10
"""
    res = analyze(resume)
    assert res["resume_detection"]["is_resume"] is True
    ledger = res["score_ledger"]
    assert ledger["impact_execution"]["score"] is None
    assert ledger["impact_execution"]["confidence_or_status"] == "not scored"
    assert ledger["role_alignment"]["score"] is None
    assert ledger["role_alignment"]["confidence_or_status"] == "not scored"

    # Active weights rescale to 1.00
    active_weights = sum(Decimal(str(v["weight"])) for v in ledger.values() if v["score"] is not None)
    assert active_weights == Decimal("1.00")


def test_bullet_length_checked_only_in_experience_and_projects():
    resume = """
Jordan Kim
jordan.kim@example.com | +1 415 555 0101

Summary
- Enthusiastic engineer.
- Ready to learn.

Skills
- Python
- FastAPI
- SQL

Experience
Software Engineer | Acme Corp | 2022 - 2024
- Designed and shipped Python microservices handling 5,000 requests per minute with 99.9% uptime.

Education
B.S. Computer Engineering | 2018 - 2022
- Dean's List.
"""
    res = analyze(resume)
    # Only the 1 Experience bullet should be counted in bullet_quality, not Summary/Skills/Education bullets
    assert res["impact_analysis"]["bullet_quality"]["bullet_count"] == 1


def test_out_of_place_dates_flagged_without_guessing():
    resume = """
Taylor Brooks
taylor.brooks@example.com | +1 202 555 0144

Skills
Python, SQL, Docker (2021 - 2023)

Experience
Software Developer | Nova Labs
- Built internal ETL pipelines processing 2M records daily in Python and SQL.

Education
B.S. Computer Science | 2017 - 2021
"""
    res = analyze(resume)
    flags = res["structure_audit"].get("out_of_place_date_flags", [])
    assert len(flags) >= 1


def test_civil_and_mechanical_resumes_and_missing_headings_and_non_resume():
    civil_resume = """
Priya Nair
priya.nair@example.com | +91 98111 22334

Summary
Civil Engineer experienced in structural design and site supervision.

Skills
AutoCAD, STAAD.Pro, Revit, Primavera P6, Concrete Mix Design

Experience
Site Engineer | Metro Infra Ltd | 2021 - 2024
- Supervised reinforced concrete foundation works across 3 viaduct spans, cutting rework by 18%.

Education
B.E. Civil Engineering | 2017 - 2021
"""
    mech_resume = """
David Chen
david.chen@example.com | +1 312 555 0188

Summary
Mechanical Engineer focused on thermal systems and CAD modeling.

Skills
SolidWorks, ANSYS, AutoCAD, GD&T, MATLAB

Experience
Mechanical Design Engineer | Apex Robotics | 2020 - 2024
- Modeled 14 sheet-metal enclosures in SolidWorks, reducing assembly time by 22%.

Education
B.S. Mechanical Engineering | 2016 - 2020
"""
    missing_headings_resume = """
Chris Morgan
chris.morgan@example.com | +1 650 555 0122

Backend developer with 3 years of experience building scalable REST APIs and distributed services.

Python, FastAPI, PostgreSQL, Docker, Kubernetes, Redis

Backend Engineer | Streamline Corp | 2022 - 2025
- Built asynchronous FastAPI services serving 10,000+ daily active users with 40% lower latency.

B.S. Computer Science | 2018 - 2022
"""
    non_resume = "Mix 2 cups flour, 1 cup sugar, 2 eggs, and bake at 180C for 30 minutes."

    c_res = analyze(civil_resume)
    m_res = analyze(mech_resume)
    mh_res = analyze(missing_headings_resume)
    nr_res = analyze(non_resume)

    assert c_res["resume_detection"]["is_resume"] is True
    assert m_res["resume_detection"]["is_resume"] is True
    assert mh_res["resume_detection"]["is_resume"] is True
    assert "summary" in mh_res["structure_audit"]["detected_sections"]
    assert any(r["lost"] > 0 and "heading" in r["rule"].lower() for r in mh_res["structure_audit"]["rule_breakdown"])
    assert nr_res["resume_detection"]["is_resume"] is False


def test_wrapped_ocr_and_scrambled_columns():
    wrapped_ocr = """
Elena Vance
elena.vance@example.com | +1 408 555 0177

Skills
Python, FastAPI, Docker, PostgreSQL

Experience
Software Engineer | Orbit Systems | 2022 - 2025
- Built micro- services for real-time telemetry ingestion handling
  25,000 events per second with 99.95% reliability.

Education
B.S. Computer Science | 2018 - 2022
"""
    scrambled_columns = """
Marcus Lee | marcus.lee@example.com | +1 617 555 0166
Skills: Python, SQL, React | Experience: Data Analyst | FinTech Co | 2021 - 2024
- Automated SQL reporting pipelines cutting manual effort by 50%.
Education: B.S. Data Science | 2017 - 2021
"""
    w_res = analyze(wrapped_ocr)
    s_res = analyze(scrambled_columns)

    assert w_res["resume_detection"]["is_resume"] is True
    assert w_res["impact_analysis"]["bullet_quality"]["bullet_count"] == 1
    assert any("hyphen" in issue.lower() or "wrap" in issue.lower() for issue in w_res["ocr_hygiene"]["issues"])

    assert s_res["resume_detection"]["is_resume"] is True
    assert "experience" in s_res["structure_audit"]["detected_sections"]
    assert "skills" in s_res["structure_audit"]["detected_sections"]
    assert "education" in s_res["structure_audit"]["detected_sections"]


def test_jd_stack_expansion_and_semantic_similarity():
    resume = """
Dana Park
dana.park@example.com | +1 415 555 0199

Summary
Full-Stack Engineer building scalable web applications.

Skills
MERN Stack, TypeScript, Docker, PostgreSQL

Experience
Full-Stack Developer | CloudCore | 2022 - 2025
- Built REST APIs and real-time dashboards using MERN Stack, reducing page load time by 42%.

Education
B.S. Computer Science | 2018 - 2022
"""
    jd = "Looking for a Full-Stack Engineer experienced with MongoDB, Express, React, Node.js, and Docker."
    res = analyze(resume, job_description=jd)
    assert res["mode"] == "job_description"
    ja = res["job_alignment"]
    matched_lower = {k.lower() for k in ja["required_matched"] + ja["preferred_matched"]}
    for tech in ("mongodb", "express", "react", "node.js", "docker"):
        assert tech in matched_lower
    assert "semantic_similarity" in ja and ja["semantic_similarity"] > 0.0

