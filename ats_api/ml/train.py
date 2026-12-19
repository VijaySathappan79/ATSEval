"""Reproducible ML Training, Evaluation, Dataset Validation, and Packaging Pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from ats_api.services.config_loader import CONFIG_DIR, DomainTaxonomy, get_default_domain_taxonomy

DEFAULT_CORPUS_PATH = Path(__file__).resolve().parents[1] / "resume_corpus.json"
DEFAULT_TRAIN_CFG_PATH = CONFIG_DIR / "ml_training.v1.json"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def validate_dataset(records: List[Dict[str, Any]]) -> Tuple[List[Dict[str, str]], List[str]]:
    """Validate labeled resume records and return clean samples + validation warnings."""
    if not isinstance(records, list):
        raise ValueError("Dataset must be a JSON list of labeled records.")
    clean: List[Dict[str, str]] = []
    warnings: List[str] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            warnings.append(f"Row {idx}: skipped non-dict entry")
            continue
        text = str(rec.get("text", "")).strip()
        role = str(rec.get("role", "")).strip()
        skills_raw = str(rec.get("skills_raw", "")).strip()
        if not text or not role:
            warnings.append(f"Row {idx}: missing 'text' or 'role'")
            continue
        if role == "General / Software Professional":
            continue
        clean.append({"text": f"{text} {skills_raw}".strip(), "role": role})
    if not clean:
        raise ValueError("Dataset validation failed: zero valid labeled samples.")
    return clean, warnings


def train_and_evaluate(
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    train_cfg_path: Path = DEFAULT_TRAIN_CFG_PATH,
    taxonomy: Optional[DomainTaxonomy] = None,
    output_dir: Path = DEFAULT_MODEL_DIR,
) -> Dict[str, Any]:
    """Train role classifier + LSA space, evaluate on held-out split, and package versioned artifact."""
    tax = taxonomy or get_default_domain_taxonomy()
    cfg = json.loads(Path(train_cfg_path).read_text(encoding="utf-8"))
    raw_records = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    clean_samples, warnings = validate_dataset(raw_records)

    texts = [s["text"] for s in clean_samples]
    labels = [s["role"] for s in clean_samples]

    seed = int(cfg.get("random_seed", 42))
    test_size = float(cfg.get("test_size", 0.2))
    X_train_txt, X_eval_txt, y_train, y_eval = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )

    # Evaluate on leak-free held-out split (anchors only in train split)
    anchor_rep = int(cfg.get("anchor_repeat", 6))
    X_train_eval_txt = list(X_train_txt)
    y_train_eval = list(y_train)
    for role, anchor_text in tax.role_anchors.items():
        for _ in range(anchor_rep):
            X_train_eval_txt.append(anchor_text)
            y_train_eval.append(role)

    tfidf_cfg = cfg["tfidf"]
    eval_vec = TfidfVectorizer(
        ngram_range=tuple(tfidf_cfg["ngram_range"]),
        max_features=int(tfidf_cfg["max_features"]),
        sublinear_tf=bool(tfidf_cfg["sublinear_tf"]),
        stop_words="english",
    )
    X_train = eval_vec.fit_transform(X_train_eval_txt)
    X_eval = eval_vec.transform(X_eval_txt)

    clf_cfg = cfg["classifier"]
    eval_clf = LogisticRegression(
        C=float(clf_cfg["C"]),
        max_iter=int(clf_cfg["max_iter"]),
        class_weight=clf_cfg["class_weight"],
    )
    eval_clf.fit(X_train, y_train_eval)
    eval_preds = eval_clf.predict(X_eval)

    # Fit production artifact on full validated corpus + configurable role anchors
    full_texts = list(texts)
    full_labels = list(labels)
    for role, anchor_text in tax.role_anchors.items():
        for _ in range(anchor_rep):
            full_texts.append(anchor_text)
            full_labels.append(role)

    metrics = {
        "eval_accuracy": round(float(accuracy_score(y_eval, eval_preds)), 4),
        "eval_macro_f1": round(float(f1_score(y_eval, eval_preds, average="macro", zero_division=0)), 4),
        "train_samples": len(X_train_eval_txt),
        "eval_samples": len(X_eval_txt),
    }

    vectorizer = TfidfVectorizer(
        ngram_range=tuple(tfidf_cfg["ngram_range"]),
        max_features=int(tfidf_cfg["max_features"]),
        sublinear_tf=bool(tfidf_cfg["sublinear_tf"]),
        stop_words="english",
    )
    classifier = LogisticRegression(
        C=float(clf_cfg["C"]),
        max_iter=int(clf_cfg["max_iter"]),
        class_weight=clf_cfg["class_weight"],
    )
    X_full = vectorizer.fit_transform(full_texts)
    classifier.fit(X_full, full_labels)
    n_comp = min(int(cfg.get("svd_components", 32)), X_full.shape[0] - 1, X_full.shape[1] - 1)
    svd = TruncatedSVD(n_components=max(4, n_comp), random_state=seed)
    svd.fit(X_full)

    anchor_roles = list(tax.role_anchors.keys())
    anchor_lsa = svd.transform(vectorizer.transform([tax.role_anchors[r] for r in anchor_roles]))

    output_dir.mkdir(parents=True, exist_ok=True)
    version = str(cfg.get("model_version", "1.0.0"))
    artifact_path = output_dir / "role_classifier.v1.pkl"
    meta_path = output_dir / "role_classifier.v1.meta.json"

    artifact = {
        "version": version,
        "vectorizer": vectorizer,
        "classifier": classifier,
        "svd": svd,
        "anchor_roles": anchor_roles,
        "anchor_lsa": anchor_lsa,
    }
    with open(artifact_path, "wb") as f:
        pickle.dump(artifact, f)

    dataset_hash = hashlib.sha256(Path(corpus_path).read_bytes()).hexdigest()[:16]
    metadata = {
        "model_version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "taxonomy_version": tax.version,
        "dataset_sha256_prefix": dataset_hash,
        "validation_warnings": warnings,
        "metrics": metrics,
        "training_config": cfg,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train, evaluate, and package ATSEval ML role classifier.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CFG_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args(argv)
    meta = train_and_evaluate(corpus_path=args.corpus, train_cfg_path=args.config, output_dir=args.output_dir)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
