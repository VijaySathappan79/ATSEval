# ATSEval API Documentation

**ATSEval** is a stateless, evidence-grounded engineering resume evaluation API built with FastAPI and Pydantic. It supports **`resume_only`**, **`job_description`**, and **`rejected`** (non-resume detection) outcomes.

> **Important Scope & Limitations:** Scores are deterministic, uncalibrated estimates (0–100) under the repository's versioned rubric—not hiring probabilities or benchmarks against commercial ATS products. Raw `resume_text` and `job_description` payloads are never logged or persisted.

---

## 1. Running the Server

```bash
# Development / local run
uvicorn ats_api.main:app --host 0.0.0.0 --port 8000

# Compatibility entrypoint
python app.py
```

Interactive OpenAPI documentation is automatically served at:
- **Swagger UI:** `GET /docs`
- **ReDoc:** `GET /redoc`
- **OpenAPI Schema:** `GET /openapi.json`

### Middleware & Response Headers
Every HTTP response includes:
- `X-Request-ID`: Echoes the client-supplied `X-Request-ID` header or generates a UUID4 hex string.
- `X-Process-Time-Ms`: Request processing duration in milliseconds.

---

## 2. Endpoints

### `GET /health`
Returns API, spaCy NER model, ML role classifier, taxonomy, locale pack, and local RAG knowledge-base readiness.

- Returns `"status": "ok"` when both `spacy_model_ready` and `ml_classifier_ready` are `true`, or `"status": "degraded"` when running with rule-based NLP fallback.

#### Example Response (`200 OK`)
```json
{
  "status": "degraded",
  "spacy_model_ready": false,
  "spacy_model": "./ner_model",
  "ml_classifier_ready": true,
  "rag_ready": true,
  "rag_kb_version": "1.0.0",
  "versions": {
    "api_version": "1.0.0",
    "rubric_version": "1.0.0",
    "taxonomy_version": "1.0.0",
    "locale_pack_version": "1.0.0",
    "rag_kb_version": "1.0.0"
  },
  "llm_configured": false,
  "model_error": "spacy package not installed; using rule-based entity extraction fallback."
}
```

---

### `POST /api/v1/ats/analyze`
Evaluates a resume in **`resume_only`** mode (when `job_description` is omitted) or **`job_description`** mode (when `job_description` is supplied). Extra unknown request fields are rejected (`extra="forbid"`).

#### Request Body (`AnalyzeRequest`)
| Field | Type | Required | Constraints / Default | Description |
|---|---|---|---|---|
| `resume_text` | `string` | Yes | `1` to `200,000` chars | Plain or OCR-extracted resume text. Treated as untrusted input. |
| `job_description` | `string \| null` | No | max `100,000` chars, `null` | Optional job description enabling `job_description` mode. |
| `target_role` | `string \| null` | No | max `200` chars, `null` | Optional target role; preserved verbatim even if unmapped. |
| `locale` | `string \| null` | No | max `32` chars, `null` | Optional language code (`en`, `de`, `fr`, `es`). |
| `region` | `string \| null` | No | max `32` chars, `null` | Optional region code (`US`, `IN`, `DE`). |
| `custom_weights` | `object \| null` | No | `Dict[str, float] \| null` | Optional keyword weight overrides in `job_description` mode. |
| `top_n_recommendations` | `integer` | No | `0` to `50`, default `10` | Maximum number of prioritized suggestions returned. |

#### Example Request (`resume_only` mode)
```bash
curl -X POST http://localhost:8000/api/v1/ats/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "Alex Rivera\nFull-Stack Developer interested in Web Development & Distributed Systems\nalex.rivera@example.com | +1-555-019-2834 | https://github.com/alexrivera\n\nTechnical Skills\nMERN Stack, TypeScript, REST APIs, PostgreSQL\n\nWork History\nBackend Developer | CloudScale Inc | Jan 2023 - Present\n- Built low-latency REST APIs using Node.js and Express, reducing p95 latency by 35% across 12 services.\n\nEducation\nB.S. in Computer Science, State University | 2019 - 2023",
    "target_role": "Backend Software Engineer",
    "locale": "en",
    "region": "US",
    "top_n_recommendations": 10
  }'
```

#### Example Request (`job_description` mode)
```bash
curl -X POST http://localhost:8000/api/v1/ats/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "...",
    "job_description": "Seeking a Backend Engineer with Python, FastAPI, PostgreSQL, Docker, and Kubernetes.",
    "top_n_recommendations": 5
  }'
```

---

## 3. Response Schema (`AnalyzeResponse`)

### Top-Level Fields
| Field | Type | Description |
|---|---|---|
| `mode` | `"resume_only" \| "job_description" \| "rejected"` | Evaluation mode, or `"rejected"` when input fails resume detection (e.g. recipe, JD, `< 30` words, or `< 2` resume signals). |
| `locale_status` | `object` | Detected/requested locale, region, and limitation notice if unsupported. |
| `resume_detection` | `object` | Detection verdict (`is_resume`, `signals_found`, `message`, `warning`, `reason`). |
| `overall_score` | `number \| null` | Reconciled 7-axis score (`0.00–100.00`), or `null` when rejected. |
| `projected_score` | `number \| null` | Hypothetical score after applying listed recommendations, capped at `100.00`. |
| `projected_score_assumptions` | `string[]` | Explicit assumptions behind `projected_score`. |
| `projected_score_breakdown` | `object` | Exact reconciliation: `overall_score`, `projected_score`, `total_gain`, and `per_suggestion_gains`. |
| `score_ledger` | `Dict[str, DimensionLedger]` | Per-dimension breakdown with `score`, `weight`, `weighted_points`, `evidence_used`, `deductions_or_bonuses`, and `confidence_or_status`. |
| `inferred_profile` | `InferredProfile \| null` | `supplied_target_role`, `likely_role`, `confidence`, `top_roles`, `evidence`, `abstention_reason`, `estimated_years_experience`, and `experience_derivation`. |
| `extracted_entities` | `Dict[str, string[]]` | Grouped entities (`SKILL`, `ORG`, `DEGREE`, `CERTIFICATION`, `DATE`, `GPE`, `CANDIDATE_TERM`, etc.). |
| `weighted_keywords` | `WeightedKeyword[]` | Extracted technical/domain keywords with `category`, `weight`, `frequency`, `sections_found`, `extraction_source`, `confidence`, `score_contribution`, and `stuffing_flag`. |
| `job_alignment` | `object \| null` | Present in `job_description` mode with matched/missing JD keywords and alignment breakdown. |
| `evidence_consistency` | `object` | Cross-section skill consistency and `relevance_analysis` (out-of-10 relevance score, `interest_details`, `evidence_map`, `skills_with_no_evidence`, `unlinked_projects`, `top_three_fixes`). |
| `education_analysis` | `object` | Degrees, institutions, preserved original grades/scales, dates (kept separate from work experience), and honors. |
| `structure_audit` | `object` | `structure_score` (0–100), `structure_rating` (`Excellent`/`Good`/`Fair`/`Poor`), `detected_sections`, `missing_sections`, `section_order`, `section_stats`, `rule_breakdown`, `top_three_fixes`, `timeline_checks`, and `out_of_place_date_flags`. |
| `impact_analysis` | `object` | Quantified achievement bullet count (evaluated on `Experience` & `Projects` only), strong action verbs, weak phrases, and `bullet_quality`. |
| `ocr_hygiene` | `object` | `raw_word_count`, `word_count`, `estimated_pages`, `page_count_label` (`"estimated"` or `"actual"`), `issues`, and `cleanup_applied`. |
| `contact_findings` | `object` | Detected email, phone, LinkedIn, GitHub, portfolio URLs, and header location. |
| `strengths` | `string[]` | Evidence-backed strengths. |
| `gaps` | `string[]` | Identified gaps. |
| `parsing_issues` | `string[]` | Detected parsing or formatting warnings. |
| `inconsistencies` | `string[]` | Observable cross-section inconsistencies. |
| `suggestions` | `Suggestion[]` | Prioritized fixes (`priority`, `category`, `estimated_gain`, `target_section`, `evidence_and_root_cause`, `next_step`, `example_rewrite`, `rag_sources`). |
| `versions` | `Dict[str, str]` | `api_version`, `rubric_version`, `taxonomy_version`, `locale_pack_version`, `rag_kb_version`. |
| `sources` | `object[]` | Provenance references for retrieved RAG guidance. |
| `limitations` | `string[]` | Explicit evaluation limitations. |
| `disclaimer` | `string` | Non-predictive rubric disclaimer. |

### Scoring & `"not scored"` Behavior
- The 7-axis ledger evaluates: `skill_depth`, `impact_execution`, `evidence_consistency`, `structure_timeline`, `ocr_hygiene`, `contact_completeness`, and `role_alignment`.
- When a dimension cannot be assessed—such as `role_alignment` in `resume_only` mode, or `impact_execution` on a fresher resume with no `Experience`, `Projects`, or bullets—its ledger entry has `"score": null`, `"weight": 0.0`, `"weighted_points": 0.0`, and `"confidence_or_status": "not scored"`.
- Active dimension weights are deterministically rescaled using `Decimal` arithmetic so they sum to `1.00`, and `overall_score` equals the sum of active `weighted_points`.

---

## 4. Error Responses

| Status Code | `error_code` | Cause |
|---|---|---|
| `422` | FastAPI validation error | Missing `resume_text`, empty/oversized payload, invalid `top_n_recommendations`, or unknown extra fields. |
| `504` | `analysis_timeout` | Analysis exceeded `ATS_REQUEST_TIMEOUT_SECONDS`. |
| `500` | `internal_error` | Unhandled server error. |

#### Error Payload (`504` / `500`)
```json
{
  "request_id": "a1b2c3d4e5f6...",
  "error_code": "analysis_timeout",
  "detail": "Analysis timed out."
}
```

---

## 5. Configuration & Environment Variables

Configured via `ats_api/settings.py`:
- `SPACY_MODEL_PATH`: Path to trained spaCy NER model directory (default `./ner_model`).
- `ATS_REQUEST_TIMEOUT_SECONDS`: Per-request timeout in seconds.
- `ATS_LOG_LEVEL`: Logging level (`INFO`, `WARNING`, etc.).
- `ATS_CORS_ORIGINS`: Comma-separated allowed CORS origins.
- `ATS_TRUSTED_HOSTS`: Comma-separated allowed hosts for `TrustedHostMiddleware`.
