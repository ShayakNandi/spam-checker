"""Train the spam model and save it to model.joblib.

Steps:
 1. Load SpamAssassin + Enron (+ your own mail in data/own/, if any).
 2. Compare Naive Bayes and logistic regression with 5-fold cross-validation.
 3. Pick a spam threshold that keeps the ham false-positive rate under 1%.
 4. Retrain the best model on all training data and save it.

Run:  python train.py
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from classifier import MODEL_PATH
from dataset import SEED, load_all

OWN_MAIL_WEIGHT = 5      # each of your own emails counts 5x (recent mail matters more)
MAX_HAM_FPR = 0.01       # at most 1% of real mail may be flagged as spam


def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", classifier),
    ])


CANDIDATES = {
    "naive_bayes": (MultinomialNB(), {"tfidf__max_features": [20000, 50000], "clf__alpha": [0.01, 0.1, 1.0]}),
    "logistic_regression": (LogisticRegression(max_iter=2000),
                            {"tfidf__max_features": [20000, 50000], "clf__C": [1.0, 10.0]}),
}


def training_set(data):
    rows = data["public_train"] + data["own_train"]
    texts = [r["text"] for r in rows]
    labels = np.array([r["label"] for r in rows])
    weights = np.array([OWN_MAIL_WEIGHT if r["source"] == "own" else 1 for r in rows], dtype=float)
    return texts, labels, weights


def pick_threshold(labels, probs, max_fpr=MAX_HAM_FPR):
    """Lowest threshold whose ham false-positive rate is at most max_fpr."""
    ham_probs = np.sort(probs[labels == 0])
    if len(ham_probs) == 0:
        return 0.5
    allowed = int(np.floor(max_fpr * len(ham_probs)))  # how many ham may score above the threshold
    threshold = ham_probs[len(ham_probs) - allowed - 1] + 1e-9 if allowed < len(ham_probs) else 0.0
    return float(max(threshold, 0.5))  # never go below 0.5


def main():
    start = time.time()
    data = load_all()
    texts, labels, weights = training_set(data)
    if len(set(labels)) < 2:
        raise SystemExit("No training data found. Run `python data/download.py` first.")
    print(f"Training on {len(texts)} emails ({labels.sum()} spam), "
          f"including {len(data['own_train'])} of your own (weight {OWN_MAIL_WEIGHT}).")
    print(f"Found {len(data['own_train']) + len(data['own_test'])} of your own emails after removing duplicates: "
          f"{len(data['own_train'])} for training, {len(data['own_test'])} kept for testing.")

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    for name, (clf, grid) in CANDIDATES.items():
        search = GridSearchCV(make_pipeline(clf), grid, scoring="f1", cv=folds, n_jobs=-1)
        search.fit(texts, labels, clf__sample_weight=weights)
        results[name] = search
        print(f"  {name:20s} cross-validation F1 = {search.best_score_:.4f}  best settings {search.best_params_}")

    best_name = max(results, key=lambda n: results[n].best_score_)
    best = results[best_name]
    print(f"Best model: {best_name}")

    # Out-of-fold probabilities give an honest estimate for choosing the threshold.
    probs = cross_val_predict(best.best_estimator_, texts, labels, cv=folds, method="predict_proba",
                              params={"clf__sample_weight": weights}, n_jobs=-1)[:, 1]
    threshold = pick_threshold(labels, probs)
    print(f"Spam threshold: {threshold:.4f} (keeps ham false positives under {MAX_HAM_FPR:.0%})")

    pipeline = best.best_estimator_  # GridSearchCV already refit it on all training data
    model = {
        "pipeline": pipeline,
        "threshold": threshold,
        "model_name": best_name,
        "best_params": best.best_params_,
        "cv_f1": {n: float(r.best_score_) for n, r in results.items()},
        "n_train": len(texts),
        "n_own_train": len(data["own_train"]),
    }
    joblib.dump(model, MODEL_PATH, compress=3)

    Path("results").mkdir(exist_ok=True)
    summary = {k: v for k, v in model.items() if k != "pipeline"}
    Path("results/training_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"Saved {MODEL_PATH.name} in {time.time() - start:.0f}s. Next: python evaluate.py")


if __name__ == "__main__":
    main()
