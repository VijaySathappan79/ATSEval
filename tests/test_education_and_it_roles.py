from ats_api.schemas import AnalyzeResponse
from ats_api.services.analysis import analyze
from ats_api.services.education import analyze_education


def test_education_grade_scale_preservation_multiple_entries_and_unclassified():
    edu_text = (
        "M.Sc in Computer Science, University of Berlin (2020 - 2022) | 3.7/4.0 | Magna Cum Laude\n"
        "Relevant Coursework: Distributed Systems, Machine Learning\n"
        "B.Tech in Information Technology, ABC Institute (2016 - 2020) | 8.4/10\n"
        "Diplom-Informatiker, TU Munich (2014 - 2016) | 82%\n"
        "Certificate in Cloud Foundations | GPA: 3.9"
    )
    res = analyze_education(edu_text)
    assert res["informational_only"] is True
    assert "informational" in res["note"].lower()
    entries = res["entries"]
    assert len(entries) >= 3

    assert entries[0]["grade_stated"] == "3.7/4.0"
    assert entries[0]["grading_scale"] == "4.0_gpa"
    assert "Magna Cum Laude" in entries[0]["honors"]
    assert "Distributed Systems" in entries[0]["relevant_coursework"]

    assert entries[1]["grade_stated"] == "8.4/10"
    assert entries[1]["grading_scale"] == "10.0_cgpa"

    assert entries[2]["qualification"] == "Diplom-Informatiker"
    assert entries[2]["regional_convention"] == "DE/DACH"
    assert entries[2]["grade_stated"] == "82%"
    assert entries[2]["grading_scale"] == "percentage"

    # Unscaled GPA: 3.9 -> unclassified rather than guessing scale
    assert entries[3]["grading_scale"] == "unclassified"


def test_education_missing_grade_not_inferred_and_dates_excluded_from_work():
    resume = """
alex@example.com | +1-555-222-3333
SUMMARY
Mobile Developer building iOS and Android applications in Swift and Kotlin.
SKILLS
Swift, Kotlin, React Native, Flutter, Git
EDUCATION
B.Sc in Computer Science, State University (2019 - 2023)
"""
    res = analyze(resume)
    edu = res["education_analysis"]
    assert len(edu["entries"]) == 1
    assert edu["entries"][0]["grade_stated"] is None
    assert edu["entries"][0]["grading_scale"] == "not_stated"
    # Education 2019 - 2023 must NOT inflate work experience
    assert res["inferred_profile"]["estimated_years_experience"] is None
    AnalyzeResponse(**res)


def test_priority_it_and_enterprise_roles_supported():
    samples = [
        (
            "Mobile Developer",
            "dev@example.com | +1-555-100-0001\nSUMMARY\nMobile Developer building iOS and Android applications.\nEXPERIENCE\nMobile Engineer (Jan 2022 - Present) built Swift Kotlin React Native Flutter apps with Xcode and REST API for 50k+ users.\nEDUCATION\nB.Tech in Computer Science (2017 - 2021)",
        ),
        (
            "Solutions Architect / Cloud Architect",
            "dev@example.com | +1-555-100-0002\nSUMMARY\nSolutions Architect designing multi-region cloud systems.\nEXPERIENCE\nCloud Architect (Jan 2021 - Present) architected AWS Azure GCP System Design Microservices and Cloud Migration platforms for enterprise clients.\nEDUCATION\nB.Tech in Computer Science (2016 - 2020)",
        ),
        (
            "Technical Product Manager",
            "dev@example.com | +1-555-100-0003\nSUMMARY\nTechnical Product Manager leading platform roadmaps.\nEXPERIENCE\nTechnical Product Manager (Jan 2021 - Present) owned Product Management Product Roadmap PRDs User Stories A/B Testing and SQL metrics across 4 product teams using Jira and Agile.\nEDUCATION\nMBA in Technology Management (2018 - 2020)",
        ),
        (
            "IT Support / Systems Administrator",
            "dev@example.com | +1-555-100-0004\nSUMMARY\nIT Support and Systems Administrator managing enterprise networks.\nEXPERIENCE\nSystems Administrator (Jan 2021 - Present) administered Active Directory Windows Server Linux DNS DHCP TCP/IP and ITIL Service Desk for 500+ endpoints.\nEDUCATION\nB.Sc in Information Technology (2017 - 2020)",
        ),
        (
            "Enterprise Applications Consultant / Administrator",
            "dev@example.com | +1-555-100-0005\nSUMMARY\nEnterprise Applications Consultant implementing ERP and CRM.\nEXPERIENCE\nEnterprise Consultant (Jan 2021 - Present) configured SAP Salesforce ServiceNow PeopleSoft CRM ERP ITSM and ABAP workflows for global operations.\nEDUCATION\nB.Tech in Information Technology (2016 - 2020)",
        ),
    ]
    for expected_role, text in samples:
        res = analyze(text)
        assert res["inferred_profile"]["likely_role"] == expected_role
