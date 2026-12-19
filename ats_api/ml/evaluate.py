"""Evaluation, Deduplication, Wilson Confidence Intervals, and Release-Gate Script."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Tuple

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from ats_api.rag.ingest import DEFAULT_KB_PATH, evaluate_retrieval, validate_and_chunk_kb
from ats_api.services.analysis import analyze
from ats_api.services.config_loader import CONFIG_DIR, get_default_domain_taxonomy, load_rag_kb

CORPUS_PATH = Path(__file__).resolve().parents[1] / "resume_corpus.json"
GOLD_SET_PATH = CONFIG_DIR / "eval_gold_set.v1.json"


def _wilson_ci(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score confidence interval for binomial proportions."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def evaluate_gold_set(gold_path: Path = GOLD_SET_PATH) -> Dict[str, Any]:
    """Evaluate role accuracy, section P/R/F1, and ledger reconciliation on held-out gold cases."""
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    cases = gold["cases"]

    role_hits = 0
    reconciled_hits = 0
    sec_tp = sec_fp = sec_fn = 0

    for case in cases:
        res = analyze(
            resume_text=case["resume_text"],
            target_role=case.get("supplied_target_role"),
        )
        # Role match (including abstention / null for unfamiliar target role)
        if res["inferred_profile"]["likely_role"] == case["expected_role"]:
            role_hits += 1

        # Section detection P/R/F1
        pred_secs = set(res["structure_audit"]["detected_sections"])
        exp_secs = set(case["expected_sections"])
        sec_tp += len(pred_secs & exp_secs)
        sec_fp += len(pred_secs - exp_secs)
        sec_fn += len(exp_secs - pred_secs)

        # Ledger reconciliation
        pts_sum = sum(Decimal(str(v["weighted_points"])) for v in res["score_ledger"].values())
        if abs(float(pts_sum) - float(res["overall_score"])) <= 0.02:
            reconciled_hits += 1

    n = len(cases)
    sec_prec = sec_tp / max(1, sec_tp + sec_fp)
    sec_rec = sec_tp / max(1, sec_tp + sec_fn)
    sec_f1 = (2 * sec_prec * sec_rec / max(1e-9, sec_prec + sec_rec))

    return {
        "gold_set_version": gold["version"],
        "provenance": gold["provenance"],
        "sample_size": n,
        "role_accuracy": round(role_hits / max(1, n), 4),
        "role_accuracy_95ci": list(_wilson_ci(role_hits, n)),
        "section_precision": round(sec_prec, 4),
        "section_recall": round(sec_rec, 4),
        "section_f1": round(sec_f1, 4),
        "ledger_reconciliation_pass_rate": round(reconciled_hits / max(1, n), 4),
        "thresholds": gold["acceptance_thresholds"],
    }


def run_benchmark(corpus_path: Path = CORPUS_PATH, gold_path: Path = GOLD_SET_PATH) -> Dict[str, Any]:
    raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    tax = get_default_domain_taxonomy()

    seen_hashes = set()
    unique_records: List[Dict[str, str]] = []
    for rec in raw:
        txt = " ".join(str(rec.get("text", "")).split())
        role = str(rec.get("role", "")).strip()
        if not txt or not role or role == "General / Software Professional":
            continue
        h = hashlib.sha256(txt[:400].lower().encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        unique_records.append({"text": f"{txt} {rec.get('skills_raw', '')}".strip(), "role": role})

    class_counts = Counter(r["role"] for r in unique_records)
    eligible = [r for r in unique_records if class_counts[r["role"]] >= 4]
    texts = [r["text"] for r in eligible]
    labels = [r["role"] for r in eligible]

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )

    det_preds = []
    anchor_tokens = {role: set(anchor.lower().split()) for role, anchor in tax.role_anchors.items()}
    for txt in X_test:
        toks = set(txt.lower().split())
        det_preds.append(max(anchor_tokens, key=lambda r: len(toks & anchor_tokens[r])))

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, sublinear_tf=True, stop_words="english")
    X_tr_vec = vec.fit_transform(X_train)
    X_te_vec = vec.transform(X_test)
    clf = LogisticRegression(C=1.5, max_iter=600, class_weight="balanced")
    clf.fit(X_tr_vec, y_train)
    ml_probs = clf.predict_proba(X_te_vec)
    ml_preds = clf.classes_[ml_probs.argmax(axis=1)]
    max_probs = ml_probs.max(axis=1)

    abstain_thresh = 0.35
    covered_idx = [i for i, p in enumerate(max_probs) if p >= abstain_thresh]
    coverage = round(len(covered_idx) / max(1, len(y_test)), 4)
    covered_f1 = (
        round(
            float(f1_score([y_test[i] for i in covered_idx], [ml_preds[i] for i in covered_idx], average="macro", zero_division=0)),
            4,
        )
        if covered_idx
        else 0.0
    )

    kb_raw = json.loads(DEFAULT_KB_PATH.read_text(encoding="utf-8"))
    kb = load_rag_kb(DEFAULT_KB_PATH)
    docs, rag_audit = validate_and_chunk_kb(kb, kb_provenance=kb_raw.get("provenance"))
    rag_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    mat = rag_vec.fit_transform([d["text"] for d in docs])
    svd = TruncatedSVD(n_components=min(10, mat.shape[0] - 1, mat.shape[1] - 1), random_state=42)
    doc_lsa = svd.fit_transform(mat)
    rag_metrics = evaluate_retrieval(docs, rag_vec, svd, doc_lsa)

    gold_eval = evaluate_gold_set(gold_path)
    thresh = gold_eval["thresholds"]
    gate_checks = {
        "rag_recall_at_3": rag_metrics["recall_at_3"] >= thresh["rag_recall_at_3_min"],
        "gold_role_accuracy": gold_eval["role_accuracy"] >= thresh["gold_role_accuracy_min"],
        "ledger_reconciliation": gold_eval["ledger_reconciliation_pass_rate"] >= thresh["ledger_reconciliation_min"],
    }

    return {
        "dataset_provenance": {
            "source": "Mined from Kaggle resume NER dataset (data.json); weakly labeled via Designation rules",
            "raw_records": len(raw),
            "deduplicated_eligible_records": len(eligible),
            "duplicates_removed": len(raw) - len(unique_records),
            "class_balance": dict(class_counts),
        },
        "ablation_role_inference": {
            "eval_split_size": len(y_test),
            "deterministic_baseline": {
                "accuracy": round(float(accuracy_score(y_test, det_preds)), 4),
                "macro_f1": round(float(f1_score(y_test, det_preds, average="macro", zero_division=0)), 4),
            },
            "ml_only_no_abstention": {
                "accuracy": round(float(accuracy_score(y_test, ml_preds)), 4),
                "macro_f1": round(float(f1_score(y_test, ml_preds, average="macro", zero_division=0)), 4),
                "confusion_matrix_labels": sorted(set(y_test)),
                "confusion_matrix": confusion_matrix(y_test, ml_preds, labels=sorted(set(y_test))).tolist(),
            },
            "ml_with_abstention": {
                "threshold": abstain_thresh,
                "coverage": coverage,
                "covered_macro_f1": covered_f1,
            },
        },
        "rag_retrieval_eval": {**rag_metrics, "ingestion_audit": rag_audit},
        "gold_set_eval": gold_eval,
        "release_gate": {
            "passed": all(gate_checks.values()),
            "checks": gate_checks,
        },
        "limitations": {
            "overall_score_accuracy": "UNVALIDATED: No independent human-reviewed gold rubric score dataset exists yet.",
            "spacy_ner_eval": "Skipped when spacy package is unavailable in the runtime environment.",
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
