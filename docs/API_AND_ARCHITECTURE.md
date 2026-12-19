# ATSEval — API & Architecture Documentation

**API Version:** `3.0.0` | **Rubric Version:** `2.0.0` | **RAG KB Version:** `KB-v1.0`

ATSEval is a stateless, evidence-grounded engineering resume evaluation service built with **FastAPI**, **Pydantic v2**, **scikit-learn**, and an optional **spaCy** NER pipeline. It supports both **`resume_only`** and **`job_description`** modes, plus an interactive CLI (`cli.py`).

> [!NOTE]
> **Scope & Limitations:** Scores (`0–100` overall and `0–10` relevance) are uncalibrated rubric-based indicators for engineering resumes. They are **not** validated hiring probabilities and do **not** predict ATS filtering or interview outcomes.

---

## 1. Architecture Overview

Every request flows through a single authoritative, stateless pipeline (`ats_api/services/analysis.py`) shared by both the FastAPI API and CLI:

1. **Locale Detection (`locale.py`):** Resolves user-supplied `locale`/`region` or conservatively detects `en`, `de`, `fr`, `es`, or unsupported scripts without inferring protected traits.
2. **OCR Cleanup & Hygiene (`text_cleaner.py`):** Normalizes Unicode (`NFKC`), repairs mojibake/ligatures and broken hyphenated wraps (`architec-\nture`, `micro- services`), preserves technical tokens (`C++`, `C#`, `.NET`, `Node.js`, `CI/CD`, `SQL`, URLs, emails, international phones), and records hygiene issues.
3. **Section Segmentation (`scoring.py`):** Uses multilingual `section_vocabularies` to detect `summary`, `experience`, `projects`, `skills`, `education`, `certifications`, and `interests`, preserving `WorkUnit` boundaries (job/project title + bullets).
4. **Hybrid Entity Extraction (`entities.py`):** Runs pluggable `EntityExtractorProvider`s (optional Kaggle-trained `ner_model/` via spaCy + `TaxonomyAndCandidateExtractor`), masking interest clauses and URLs/emails so stated interests are never misclassified as skills.
5. **Pre-Scoring Resume Detection (`resume_detector.py`):** Checks 4 signals (`email_or_phone`, `at_least_two_headings`, `degree_or_job_entry`, `skills_list`), minimum word count (`30`), and JD phrases (`"we are looking for"`, `"apply now"`). Rejects non-resumes (`mode: "rejected"`) before any scoring occurs.
6. **Profile & Timeline Inference (`profile.py`):** Predicts engineering role families (`MLRoleClassifier`) with abstention on weak signals and preserves unknown `target_role` verbatim. Parses employment timelines separately from education dates, merges overlapping ranges, and flags year-only ranges as approximate.
7. **Relevance & 7-Axis Scoring (`relevance.py`, `scoring.py`):** Builds a single `evidence_map` (`interest -> skill -> work_unit -> bullets`) for `0–10` relevance, computes all 7 dimensions (`0–100`), and reconciles `overall_score` via `Decimal` (`ROUND_HALF_UP`).
8. **Grounded Recommendations & RAG (`rag.py`, `recommendations.py`):** Retrieves curated guidance (`KB-v1.0`) with source IDs, caps `estimated_gain` by remaining dimension headroom, and labels `projected_score` as hypothetical.

---

## 2. API Reference

Interactive documentation is available at:
- **Swagger UI:** `GET /docs`
- **ReDoc:** `GET /redoc`
- **OpenAPI Schema:** `GET /openapi.json`

Every HTTP response includes `X-Request-ID` and `X-Process-Time-Ms` headers.

### `GET /health`
Returns service, model, taxonomy, and RAG readiness, versions, and fallback state.

**Example Response (`200 OK`):**
```json
{
  "status": "degraded",
  "spacy_model_ready": false,
  "spacy_model": "./ner_model",
  "ml_classifier_ready": true,
  "rag_ready": true,
  "rag_kb_version": "KB-v1.0",
  "versions": {
    "api_version": "3.0.0",
    "rubric_version": "2.0.0",
    "taxonomy_version": "1.0.0",
    "locale_pack_version": "1.0.0",
    "rag_kb_version": "KB-v1.0"
  },
  "llm_configured": false,
  "model_error": "spacy package not installed; using rule-based entity extraction fallback."
}
```
*(When `spacy` is installed and `ner_model/` loads, `status` is `"ok"` and `spacy_model_ready` is `true`.)*

### `POST /api/v1/ats/analyze`

Analyzes `resume_text` in `resume_only` mode, or `job_description` mode when `job_description` is provided. Unknown request fields are rejected (`422`).

#### Request Body (`AnalyzeRequest`)
| Field | Type | Required | Constraints | Description |
| :--- | :--- | :--- | :--- | :--- |
| `resume_text` | `string` | Yes | `1..200,000` chars | Plain or OCR-extracted resume text. |
| `job_description` | `string \| null` | No | `<= 100,000` chars | Optional JD for `job_description` mode. |
| `target_role` | `string \| null` | No | `<= 200` chars | Optional target role (preserved verbatim if unmapped). |
| `locale` | `string \| null` | No | `<= 32` chars | Optional language code (`en`, `de`, `fr`, `es`). |
| `region` | `string \| null` | No | `<= 32` chars | Optional region code (`US`, `IN`, `DE`). |
| `custom_weights` | `object \| null` | No | `Dict[str, float]` | Optional keyword weight overrides in JD mode. |
| `top_n_recommendations` | `integer` | No | `0..50` (default `10`) | Max prioritized suggestions to return. |

#### Error Responses
- **`422 Unprocessable Entity`:** Pydantic validation failure (e.g., empty `resume_text` or extra unknown fields).
- **`504 Gateway Timeout`:** `{ "request_id": "...", "error_code": "analysis_timeout", "detail": "Analysis timed out." }`
- **`500 Internal Server Error`:** `{ "request_id": "...", "error_code": "internal_error", "detail": "Internal analysis error." }`

---

## 3. Seven-Dimension Rubric & Weights

Configured in `ats_api/config/scoring_config.v2.json` (weights sum to `1.00` per mode):

| Dimension | `resume_only` Weight | `job_description` Weight | Summary of Criteria |
| :--- | :---: | :---: | :--- |
| `skill_depth` | `0.25` | `0.18` | Configured taxonomy skills, longest-span deduplication, diminishing returns (cap 4), cross-validation boost, stuffing penalty (`>= 8`). |
| `impact_execution` | `0.25` | `0.18` | Quantified bullets (`12.5` pts each, cap `50`), strong verbs (`5` pts each, cap `35`), bullet clarity (`15` pts), minus weak phrases. |
| `evidence_consistency` | `0.15` | `0.12` | Cross-section skill corroboration + `0–10` relevance alignment (`interests_backed 4.0`, `skills_used 3.5`, `work_fits 2.5`). |
| `structure_timeline` | `0.15` | `0.12` | 100-pt structure rating: Sections (`40`), Contact (`15`), Organisation (`15`), Length (`15`), Consistency (`15`). |
| `ocr_hygiene` | `0.12` | `0.08` | `100` minus `9` pts per OCR/wrap/column/symbol issue (cap `45`); no universal word-count penalty. |
| `contact_completeness` | `0.08` | `0.06` | `50` pts each for `email` and `phone`; optional `linkedin`, `github`, `portfolio`, `location` not penalized. |
| `role_alignment` | `0.00` | `0.26` | Informational only in `resume_only`; weighted JD requirement match percentage in `job_description` mode. |

---

## 4. Configuration, ML/RAG Lifecycle & Deployment

All domain knowledge is externalized in `ats_api/config/`:
- `domain_taxonomy.v1.json` (`ATS_DOMAIN_CONFIG_PATH`)
- `scoring_config.v2.json` (`ATS_SCORING_CONFIG_PATH`)
- `structure_rating.v1.json` (`ATS_STRUCTURE_CONFIG_PATH`)
- `interests_relevance.v1.json` (`ATS_INTERESTS_CONFIG_PATH`)
- `locale_packs.v1.json` (`ATS_LOCALE_CONFIG_PATH`)
- `rag_kb.v1.json` (`ATS_RAG_KB_PATH`)

### Refreshing Models & RAG Index
```powershell
python -m ats_api.ml.train
python -m ats_api.rag.ingest
python -m ats_api.ml.evaluate
```

### Deployment
```powershell
# Uvicorn multi-worker
uvicorn ats_api.main:app --host 0.0.0.0 --port 8000 --workers 2

# Docker
docker build -t atseval-api .
docker run -p 8000:8000 -e ATS_LOG_LEVEL=INFO atseval-api
```

### Privacy & Licensing
- **Zero Retention:** Raw `resume_text` and `job_description` payloads are processed in memory only, never persisted, and never logged.
- **Licensing:** Code is licensed under `MIT` (`LICENSE`). Third-party resume data (`resume_corpus.json` / Kaggle `data.json`) is not covered by the MIT code license.
- **RAG Ingestion License Gate:** `ats_api/rag/ingest.py` validates every document against `APPROVED_LICENSES` (`MIT`, `Apache-2.0`, `CC-BY-4.0`, `CC0-1.0`, `ESCO-Public`, `O*NET-CC-BY-4.0`), deduplicates chunks by SHA-256 hash, and emits an `ingestion_audit` report.

---

## 5. Release-Gate Evaluation & Migration Notes

### Release-Gate Evaluation (`python -m ats_api.ml.evaluate`)
- Evaluates both the deduplicated Kaggle-mined role split (`158` unique records) and the held-out gold fixture set (`ats_api/config/eval_gold_set.v1.json`) with 95% Wilson confidence intervals.
- **Blocking Thresholds:** `rag_recall_at_3 >= 0.80`, `gold_role_accuracy >= 0.70`, and `ledger_reconciliation_pass_rate == 1.0`.

### Schema & Index Migration Notes
- **`v1.0` -> `v2.0`:** Removed required `job_description`, introduced `mode: "resume_only"` and `sub_scores`.
- **`v2.0` -> `v3.0`:** Replaced `sub_scores` with the 7-axis `score_ledger` (`Decimal`-reconciled), added `resume_detection`, `locale_status`, `education_analysis`, `evidence_consistency.relevance_analysis` (`0–10` scale), `versions`, `sources`, `limitations`, and `disclaimer`.
- **Index Rollback:** Point `ATS_ML_MODEL_PATH` and `ATS_RAG_INDEX_PATH` to the previous `.pkl` artifact and restart Uvicorn.
