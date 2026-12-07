"""Evaluate the saved model and write the numbers and charts for the report.

Three tests:
 1. Held-out test split of SpamAssassin + Enron (20%, never seen in training).
 2. Cross-corpus: a fresh model with the same settings trained on Enron only,
    tested on SpamAssassin, to show how it handles mail from somewhere else.
 3. Your own recent mail: the 20% of data/own/ held out from training.
    Comparing 1 and 3 shows how much the age of the public data hurts.

Run:  python evaluate.py      (after python train.py)
Output goes to results/.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from classifier import load_model, spam_probability, word_scores
from dataset import load_all

RESULTS = Path("results")


def score(model, rows, threshold=None):
    if not rows:
        return None
    threshold = model["threshold"] if threshold is None else threshold
    labels = np.array([r["label"] for r in rows])
    preds = (spam_probability(model, [r["text"] for r in rows]) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {
        "emails": len(rows), "spam": int(labels.sum()), "ham": int(len(labels) - labels.sum()),
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "ham_false_positive_rate": fp / (fp + tn) if (fp + tn) else None,
        "confusion_matrix [[tn, fp], [fn, tp]]": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "_labels": labels, "_preds": preds,
    }


def save_confusion_matrix(result, title, filename):
    ConfusionMatrixDisplay.from_predictions(result["_labels"], result["_preds"],
                                            display_labels=["ham", "spam"], cmap="Blues", colorbar=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(RESULTS / filename, dpi=150)
    plt.close()


def cross_corpus(model, data):
    rows = data["public_train"] + data["public_test"]
    enron = [r for r in rows if r["source"] == "enron"]
    spamassassin = [r for r in rows if r["source"] == "spamassassin"]
    if not enron or not spamassassin:
        return None
    pipeline = clone(model["pipeline"])
    pipeline.fit([r["text"] for r in enron], [r["label"] for r in enron])
    enron_model = {"pipeline": pipeline, "threshold": 0.5}
    return score(enron_model, spamassassin)


def main():
    RESULTS.mkdir(exist_ok=True)
    model = load_model()
    data = load_all()
    report = {
        "model": model["model_name"], "threshold": model["threshold"],
        "1_public_test_split": score(model, data["public_test"]),
        "2_cross_corpus_train_enron_test_spamassassin": cross_corpus(model, data),
        "3_own_recent_mail_held_out": score(model, data["own_test"]),
    }

    for key, title, filename in [
        ("1_public_test_split", "Public test split (2002-2006 mail)", "confusion_public.png"),
        ("2_cross_corpus_train_enron_test_spamassassin", "Cross-corpus: Enron -> SpamAssassin", "confusion_cross_corpus.png"),
        ("3_own_recent_mail_held_out", "Your recent mail (held out)", "confusion_own.png"),
    ]:
        if report[key]:
            save_confusion_matrix(report[key], title, filename)

    clean = {k: ({kk: vv for kk, vv in v.items() if not kk.startswith("_")} if isinstance(v, dict) else v)
             for k, v in report.items()}
    (RESULTS / "metrics.json").write_text(json.dumps(clean, indent=2))

    words = model["pipeline"].named_steps["tfidf"].get_feature_names_out()
    scores = word_scores(model)
    order = np.argsort(scores)
    lines = ["Top 30 spam words:"] + [f"  {words[i]}" for i in order[::-1][:30]]
    lines += ["", "Top 30 ham words:"] + [f"  {words[i]}" for i in order[:30]]
    (RESULTS / "top_words.txt").write_text("\n".join(lines) + "\n")

    print(f"Model: {model['model_name']}, threshold {model['threshold']:.3f}\n")
    print(f"{'Test':45s} {'emails':>7s} {'acc':>6s} {'prec':>6s} {'recall':>6s} {'F1':>6s} {'ham FPR':>8s}")
    for key, value in clean.items():
        if isinstance(value, dict):
            fpr = value["ham_false_positive_rate"]
            print(f"{key:45s} {value['emails']:7d} {value['accuracy']:6.3f} {value['precision']:6.3f} "
                  f"{value['recall']:6.3f} {value['f1']:6.3f} {fpr if fpr is None else round(fpr, 4)!s:>8s}")
        elif value is None and key[0].isdigit():
            print(f"{key:45s} (skipped: no data)")
    if clean["1_public_test_split"] and clean["3_own_recent_mail_held_out"]:
        public, own = clean["1_public_test_split"], clean["3_own_recent_mail_held_out"]
        # With no ham in your own mail, precision and F1 are meaningless there
        # (every flagged email is spam by definition), so compare spam recall.
        metric = "f1" if own["ham"] > 0 else "recall"
        gap = public[metric] - own[metric]
        print(f"\nDrift gap (public {metric} minus your-mail {metric}): {gap:+.3f}")
        if metric == "recall":
            print("  (your mail has no ham, so only the share of spam caught can be compared)")
    print(f"\nWrote results/metrics.json, results/top_words.txt and confusion matrix charts.")


if __name__ == "__main__":
    main()
