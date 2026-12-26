from decimal import Decimal
from ats_api.services.analysis import analyze


def _assert_invariants(res):
    ledger = res["score_ledger"]
    w_sum = sum(Decimal(str(v["weight"])) for v in ledger.values())
    assert w_sum == Decimal("1.00")
    assert 0.0 <= res["overall_score"] <= res["projected_score"] <= 100.0
    assert round(res["projected_score"] - res["overall_score"], 2) <= 15.0


def test_calibration_weak_unquantified_resume():
    weak = """
Karthik Nair
karthik@example.com | +91 98111 22233
SUMMARY
Hardworking fresher looking for software role.
SKILLS
HTML, CSS, Python, SQL
EXPERIENCE
Trainee | Local IT | Jan 2024 - Jun 2024
- Worked on HTML and CSS website pages and helped with Python scripts.
- Responsible for SQL database forms and fixing minor bugs.
EDUCATION
B.Sc Computer Science | 2020 - 2023
"""
    res = analyze(weak)
    _assert_invariants(res)
    assert 30.0 <= res["overall_score"] <= 52.0


def test_calibration_keyword_stuffed_thin_proof():
    stuffed = """
Rohan Das
rohan@example.com | +91 98222 33344
SUMMARY
Full-stack cloud AI engineer.
SKILLS
Python, Java, Go, Rust, C++, JavaScript, TypeScript, React, Next.js, Angular, Node.js, Express, FastAPI, Django, Flask, Spring Boot, PostgreSQL, MySQL, MongoDB, Redis, Docker, Kubernetes, AWS, GCP, Azure, Terraform, Kafka, Spark
PROJECTS
Todo App
- Built a simple todo list using React and Node.js.
EDUCATION
B.Tech IT | 2021 - 2025
"""
    res = analyze(stuffed)
    _assert_invariants(res)
    assert 40.0 <= res["overall_score"] <= 62.0
    assert res["score_ledger"]["skill_depth"]["score"] < 75.0


def test_calibration_strong_early_career_never_hits_90():
    early = """
Alex Rivera
alex@example.com | +1 415 555 0199 | github.com/alexrivera | linkedin.com/in/alexrivera
SUMMARY
Full-Stack Engineer with experience building web apps and REST APIs.
SKILLS
Python, JavaScript, TypeScript, React, Next.js, Node.js, Express, MongoDB, PostgreSQL, Redis, Docker, Kubernetes, AWS, Git, CI/CD
EXPERIENCE
Full-Stack Engineer | WebScale Inc | Jan 2024 - Nov 2024
- Built React dashboards and Node.js REST APIs reducing p95 latency by 30% across 5,000+ users.
- Automated Docker container builds and CI/CD pipelines for staging environments.
- Integrated PostgreSQL and Redis caching for user session lookups.
PROJECTS
Realtime Task Board
- Engineered WebSocket sync supporting 400+ concurrent clients using React and MongoDB.
- Added automated unit tests covering core checkout routes.
EDUCATION
B.S. Computer Science | 2020 - 2024
"""
    res = analyze(early)
    _assert_invariants(res)
    assert 65.0 <= res["overall_score"] <= 82.0
    assert res["overall_score"] < 85.0
    assert res["projected_score"] < 95.0


def test_calibration_exceptional_senior_resume_reaches_83_plus():
    senior = """
Elena Rostova
elena.rostova@example.com | +1 408 555 0177 | github.com/elenarostova | linkedin.com/in/elenarostova
SUMMARY
Staff Backend & Distributed Systems Engineer with 8+ years architecting high-throughput cloud platforms.
SKILLS
Python, Go, Java, FastAPI, PostgreSQL, Redis, Apache Kafka, Docker, Kubernetes, AWS, Terraform, CI/CD, Git, Microservices, REST API
EXPERIENCE
Staff Software Engineer | CloudCore Systems | Jan 2021 - Present
- Architected Go and Python microservices handling 45,000 req/sec, reducing p99 API latency from 180ms to 32ms.
- Led migration of PostgreSQL and Apache Kafka pipelines on AWS Kubernetes, cutting annual cloud spend by $240k.
- Automated Terraform and CI/CD deployment workflows across 18 services, reducing release cycle time by 65%.
- Mentored 12 engineers and established automated integration test coverage of 94% across core APIs.
Senior Software Engineer | DataFlow Corp | Mar 2017 - Dec 2020
- Engineered distributed Redis caching and FastAPI endpoints serving 2.5M daily users with 99.98% uptime.
- Streamlined SQL query execution and batch ingestion, cutting ETL runtime from 4 hours to 22 minutes.
- Spearheaded observability dashboards and incident runbooks, reducing mean time to recovery by 55%.
PROJECTS
Open-Source Distributed Queue
- Built fault-tolerant Go and Redis task broker processing 10M+ daily jobs with 0.01% error rate.
EDUCATION
M.S. in Computer Science | Stanford University | 2015 - 2017
"""
    res = analyze(senior)
    _assert_invariants(res)
    assert 82.0 <= res["overall_score"] <= 95.0
