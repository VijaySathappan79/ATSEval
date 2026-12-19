import json

import cli
from ats_api.schemas import AnalyzeResponse
from ats_api.services.analysis import analyze

STRONG_RESUME = """
Jane Doe
jane.doe@example.com | +1-555-123-4567 | https://linkedin.com/in/janedoe | https://github.com/janedoe

SUMMARY
Backend Software Engineer with 4 years of experience designing scalable APIs, distributed data pipelines, and cloud infrastructure.

EXPERIENCE
Senior Backend Engineer, Acme Tech (Jan 2022 - Present)
• Architected FastAPI microservices in Python and PostgreSQL, reducing p95 latency by 35% for 50k+ daily users.
• Deployed Docker containers on AWS ECS and automated CI/CD pipelines across 6 production repositories.
• Optimized Redis caching layer, cutting database read load by 42% during peak traffic windows.

PROJECTS
• Built an open-source RAG document indexer using Python, Docker, and Redis with 94% retrieval accuracy.

SKILLS
Python, FastAPI, PostgreSQL, Docker, AWS, REST API, SQL, Git, Redis, CI/CD

EDUCATION
B.Tech in Computer Science, Example Institute of Technology (2017 - 2021)
"""

WEAK_RESUME = """
SUMMARY
Looking for an entry-level software role where I can learn and grow with a dynamic team and contribute to software projects in a fast-paced environment every single day.

SKILLS
Python, HTML, CSS, JavaScript, SQL

EDUCATION
B.Tech in Computer Science and Engineering from Example University
"""

JOB_DESCRIPTION = """
We are looking for a Senior Backend Engineer to join our platform team.
You will be responsible for building Python microservices and PostgreSQL databases.
Apply now with your updated resume and portfolio.
"""

RECIPE_TEXT = """
Classic Tomato Pasta Recipe
Ingredients: 400g spaghetti, 2 tablespoons olive oil, 3 cloves garlic minced, 1 can crushed tomatoes, fresh basil leaves, salt and black pepper to taste.
Instructions: Boil salted water in a large pot and cook pasta for 9 minutes until al dente.
Saute garlic in olive oil for 2 minutes, add crushed tomatoes, simmer for 15 minutes, toss with pasta, and serve hot with basil.
"""


def test_strong_resume_detection_and_structure_rating():
    res = analyze(STRONG_RESUME)
    assert res["resume_detection"]["is_resume"] is True
    assert res["resume_detection"]["signals_found"] == 4
    sa = res["structure_audit"]
    assert sa["structure_score"] >= 70.0
    assert sa["structure_rating"] in {"Good", "Excellent"}
    assert len(sa["rule_breakdown"]) == 12
    assert sum(r["max_points"] for r in sa["rule_breakdown"]) == 100.0
    assert res["ocr_hygiene"]["page_count_label"] == "estimated"
    AnalyzeResponse(**res)


def test_weak_resume_warns_or_scores_lower_with_fixes():
    res = analyze(WEAK_RESUME)
    assert res["resume_detection"]["is_resume"] is True
    assert res["resume_detection"]["signals_found"] == 3
    sa = res["structure_audit"]
    assert sa["structure_score"] < 70.0
    assert sa["structure_rating"] in {"Fair", "Poor"}
    assert len(sa["top_three_fixes"]) == 3


def test_two_signal_resume_warns_and_continues():
    two_signal = (
        "SUMMARY\n"
        "Motivated graduate looking for an entry-level opportunity to learn and grow with a collaborative team on real-world software initiatives.\n"
        "SKILLS\n"
        "Python, SQL, HTML, CSS, Excel, PowerPoint, Word, Communication, Teamwork"
    )
    res = analyze(two_signal)
    assert res["resume_detection"]["is_resume"] is True
    assert res["resume_detection"]["signals_found"] == 2
    assert res["resume_detection"]["warning"] == "This may not be a resume"


def test_rejects_job_description_recipe_and_empty_input(capsys):
    for bad_text in (JOB_DESCRIPTION, RECIPE_TEXT):
        res = analyze(bad_text)
        assert res["mode"] == "rejected"
        assert res["resume_detection"]["is_resume"] is False
        assert res["resume_detection"]["message"] == "This is not a resume."
        assert res["overall_score"] is None
        assert res["score_ledger"] == {}
        AnalyzeResponse(**res)

    rc = cli.main(["--text", "   "])
    assert rc == 1
    assert "This is not a resume." in capsys.readouterr().out


def test_actual_pdf_page_count_label():
    res = analyze(STRONG_RESUME, actual_page_count=2)
    assert res["ocr_hygiene"]["estimated_pages"] == 2
    assert res["ocr_hygiene"]["page_count_label"] == "actual"


def test_cli_outputs_in_required_order(capsys):
    rc = cli.main(["--text", STRONG_RESUME])
    assert rc == 0
    out = capsys.readouterr().out
    positions = [
        out.find("1. Detection Result"),
        out.find("2. Structure Score & Rating"),
        out.find("3. Word, Bullet & Page Counts"),
        out.find("4. Section Map"),
        out.find("5. Structure Rule Breakdown"),
        out.find("6. Top Three Fixes"),
    ]
    assert all(p != -1 for p in positions)
    assert positions == sorted(positions)
