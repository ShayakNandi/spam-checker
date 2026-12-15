"""Adversarial robustness checks (report Section 5.5).

1. ART evasion attacks (FGSM, JSMA) on the logistic regression, in TF-IDF feature space.
2. Whether the JSMA result carries over to real text.
3. A realizable "good word" attack: append the model's strongest ham words to spam.

Run from the repo root:  python report/scripts/art_attack.py
Needs: pip install -r requirements.txt adversarial-robustness-toolbox
"""
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from art.attacks.evasion import FastGradientMethod, SaliencyMapMethod
from art.estimators.classification.scikitlearn import ScikitlearnLogisticRegression

from classifier import load_model, word_scores
from preprocess import email_to_text

model = load_model()
pipe, thr = model["pipeline"], model["threshold"]
tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
texts = [email_to_text(p.read_bytes()) for p in sorted((ROOT / "demo_emails").glob("*_spam.eml"))]
X = tfidf.transform(texts).toarray().astype(np.float32)
y_spam = np.eye(2)[np.ones(len(X), int)]
y_ham = np.eye(2)[np.zeros(len(X), int)]
art_clf = ScikitlearnLogisticRegression(model=clf, clip_values=(0.0, 1.0))
words = tfidf.get_feature_names_out()

print(f"{len(X)} spam emails, clean p(spam) {clf.predict_proba(X)[:, 1].round(3).tolist()}, threshold {thr:.3f}")
for norm, eps_values in ((np.inf, [0.001, 0.002]), (2, [0.1, 0.25])):
    for eps in eps_values:
        X_adv = FastGradientMethod(art_clf, norm=norm, eps=eps).generate(X, y=y_spam)
        evaded = (clf.predict_proba(X_adv)[:, 1] < thr).sum()
        changed = (np.abs(X_adv - X) > 1e-6).sum(1).mean()
        print(f"FGSM L{norm} eps={eps}: evaded {evaded}/{len(X)}, features changed per email {changed:.0f}")

X_adv = SaliencyMapMethod(art_clf, theta=0.1, gamma=0.001, verbose=False).generate(X, y=y_ham)
print(f"JSMA theta=0.1: evaded {(clf.predict_proba(X_adv)[:, 1] < thr).sum()}/{len(X)}")
for text, clean, adv in zip(texts, X, X_adv):
    added = [words[j] for j in np.nonzero(np.abs(adv - clean) > 1e-6)[0]]
    p1 = pipe.predict_proba([text + " " + " ".join(added)])[0, 1]
    p3 = pipe.predict_proba([text + (" " + " ".join(added)) * 3])[0, 1]
    print(f"  JSMA changed {added}; as real text: once p={p1:.3f}, three times p={p3:.3f}")

scores = word_scores(model)
ham_words = [words[i] for i in np.argsort(scores) if " " not in words[i] and "token" not in words[i]][:200]
needed = []
for text in texts:
    k = next((k for k in range(201) if pipe.predict_proba([text + " " + " ".join(ham_words[:k])])[0, 1] < thr), None)
    needed.append(k)
print(f"Good-word attack: top ham words {ham_words[:8]}; words needed to evade per email: {needed}")
