"""Load the trained model, classify emails, and explain a verdict."""
import os
import warnings
from pathlib import Path

# On some Macs, NumPy's Apple Accelerate math library prints harmless
# "divide by zero / overflow / invalid value encountered in matmul" warnings
# during logistic regression. The results are unaffected, so we hide them,
# also in the worker processes used for cross-validation.
_MATMUL_WARNINGS = ["divide by zero encountered in matmul", "overflow encountered in matmul",
                    "invalid value encountered in matmul"]
for _message in _MATMUL_WARNINGS:
    warnings.filterwarnings("ignore", message=_message, category=RuntimeWarning)
_existing = [os.environ["PYTHONWARNINGS"]] if os.environ.get("PYTHONWARNINGS") else []
os.environ["PYTHONWARNINGS"] = ",".join(_existing + [f"ignore:{m}:RuntimeWarning" for m in _MATMUL_WARNINGS])

import joblib
import numpy as np

from preprocess import email_to_text

MODEL_PATH = Path(__file__).parent / "model.joblib"


def load_model(path=MODEL_PATH):
    """Returns a dict: {'pipeline', 'threshold', 'model_name', ...}."""
    return joblib.load(path)


def spam_probability(model, texts):
    return model["pipeline"].predict_proba(texts)[:, 1]


def classify_raw(model, raw_emails):
    """List of raw email bytes -> list of (is_spam, probability)."""
    texts = [email_to_text(raw) for raw in raw_emails]
    probs = spam_probability(model, texts)
    return [(p >= model["threshold"], float(p)) for p in probs]


def word_scores(model):
    """One score per vocabulary word: positive pushes toward spam, negative toward ham."""
    clf = model["pipeline"].named_steps["clf"]
    if hasattr(clf, "feature_log_prob_"):  # Naive Bayes
        return clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    return clf.coef_[0]  # logistic regression


def explain(model, raw_email, top_k=8):
    """Top words in this email pushing toward spam and toward ham."""
    text = email_to_text(raw_email)
    tfidf = model["pipeline"].named_steps["tfidf"]
    vector = tfidf.transform([text]).toarray()[0]
    contributions = vector * word_scores(model)
    words = tfidf.get_feature_names_out()
    present = np.nonzero(vector)[0]
    ranked = present[np.argsort(contributions[present])]
    toward_spam = [(words[i], float(contributions[i])) for i in ranked[::-1][:top_k] if contributions[i] > 0]
    toward_ham = [(words[i], float(contributions[i])) for i in ranked[:top_k] if contributions[i] < 0]
    return text, toward_spam, toward_ham
