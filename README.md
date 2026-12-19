<p align="center">
  <img src="docs/assets/hero.svg" alt="ATSEval — Evidence-Grounded Engineering Resume Evaluation API & CLI" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Pydantic-v2-E92063?style=for-the-badge&logo=pydantic&logoColor=white" alt="Pydantic v2" />
  <img src="https://img.shields.io/badge/Tests-50%20Passing-22c55e?style=for-the-badge&logo=pytest&logoColor=white" alt="50 Tests Passing" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="MIT License" />
</p>

---

**ATSEval** is a stateless, production-ready FastAPI service and interactive CLI built specifically for **engineering resumes** (Backend, Frontend, Full-Stack, Data/ML, Cloud/DevOps, Cybersecurity, QA/SDET, Systems, Civil, Mechanical, and IT/Enterprise roles) in both **`resume_only`** and **`job_description`** modes.

> **Documentation:** See [API_DOC.md](API_DOC.md) for the complete API contract, schemas, and examples, and [docs/API_AND_ARCHITECTURE.md](docs/API_AND_ARCHITECTURE.md) for architecture and calibration details.

---

## Architecture & Evaluation Flow

<p align="center">
  <img src="docs/assets/pipeline.svg" alt="ATSEval 5-Stage Evaluation Pipeline" width="100%" />
</p>

### Key Capabilities
- **Resume Detection Gate:** Screens out non-resumes (recipes, job descriptions, empty or `< 30`-word inputs) before scoring.
- **Universal OCR & Wrap Repair:** Joins wrapped continuation lines before splitting bullets/projects, repairs broken hyphenated wraps (`micro- services`), and flags out-of-place date ranges without guessing.
- **Work-Unit & Evidence Mapping:** Groups each job or project (title + dates + tech stack + bullets) into one `WorkUnit`, expands configured stacks (`MERN Stack` → `MongoDB`, `Express`, `React`, `Node.js` + inferred `JavaScript`), and tracks `stated_interests`, `listed_skills`, and `demonstrated_skills` separately.
- **Reconciled 7-Axis Decimal Ledger:** Uses `Decimal` (`ROUND_HALF_UP`) arithmetic. Unassessable dimensions (e.g. `role_alignment` in `resume_only` mode, or `impact_execution` when no experience/projects exist) are marked **`"not scored"`** (`score: null`) with active weights rescaled to `1.00`.
- **Zero Hardcoded Domain Rules:** Skills, aliases, stack expansions, role anchors, section vocabularies, structure rules, and scoring weights all live in versioned JSON configs under `ats_api/config/`.

---

## Seven Evaluation Dimensions (0–100 Scale)

| Dimension | Resume-Only Weight | JD Mode Weight | What It Evaluates |
|---|---:|---:|---|
| `skill_depth` | `0.22` | `0.18` | Taxonomy coverage, longest-span deduplication, diminishing returns, stuffing flags |
| `impact_execution` | `0.22` | `0.18` | Quantified bullets, action verbs, clarity (`Experience` & `Projects` only; `"not scored"` if absent) |
| `evidence_consistency` | `0.15` | `0.12` | Cross-section skill evidence & `0–10` interest-to-work relevance alignment |
| `structure_timeline` | `0.15` | `0.12` | 100-pt structure rating, heading variants, implicit summary detection, employment-only dates |
| `ocr_hygiene` | `0.12` | `0.08` | Broken wraps, mojibake, column gaps, short/garbled lines, out-of-place dates |
| `contact_completeness` | `0.08` | `0.06` | Email & phone checks; optional LinkedIn, GitHub, portfolio, and header location |
| `role_alignment` | `"not scored"` | `0.26` | Rescaled in `resume_only` mode; JD keyword/requirement match in `job_description` mode |

---

## Quick Start

### 1. Run the API Server
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn ats_api.main:app --host 0.0.0.0 --port 8000
```
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- Health Check: `GET http://localhost:8000/health`

### 2. Run the Interactive CLI
```bash
# Paste OCR text interactively
python cli.py

# Analyze a .txt, .docx, or .pdf file with optional job description
python cli.py --file resume.pdf --jd-file job_desc.txt

# Raw JSON output
python cli.py --file resume.docx --json
```

### 3. Docker Deployment
```bash
docker build -t atseval-api .
docker run -p 8000:8000 -e ATS_LOG_LEVEL=INFO atseval-api
```

---

## ML Training, RAG Ingestion & Tests

```bash
# Train & evaluate role classifier
python -m ats_api.ml.train --corpus ats_api/resume_corpus.json --config ats_api/config/ml_training.v1.json
python -m ats_api.ml.evaluate

# Run the full test suite (50 tests)
pytest -v
```

---

## Privacy, Licensing & Limitations
- **Stateless & Zero Retention:** Raw `resume_text` and `job_description` payloads are processed in memory only and never persisted or logged (logs record only `request_id`, `mode`, `overall_score`, and `word_count`).
- **Uncalibrated Rubric Estimates:** Scores are deterministic rubric estimates (`0–100`), **not** hiring probabilities or guarantees.
- **License:** Code is licensed under **MIT** ([LICENSE](LICENSE)). Derived dataset assets (`ats_api/resume_corpus.json`, `ner_model/`) originate from a public Kaggle NER dataset and retain their own third-party data terms.
