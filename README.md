# Spam Checker

A machine-learning spam filter that connects to your real mailbox. Log in with an app password, pick a folder, and see a spam or ham verdict for each recent email, along with the words that drove each decision. The app is **read-only**: it never moves, deletes, or marks your mail as read, and your password is only kept in memory while the app runs.

- **Model:** TF-IDF word and word-pair features + logistic regression (C = 10, 50,000 features). Multinomial Naive Bayes was also tried and scored slightly lower in cross-validation (F1 0.980 vs. 0.987).
- **Training data:** SpamAssassin public corpus + Enron-Spam, plus optional emails from your own inbox
- **App:** Streamlit web app on your own computer, using Python's `imaplib`

## Quick start (grader)

Requires **Python 3.9 to 3.13** (trained on Python 3.9 on macOS; also tested on 3.13 on Linux). `requirements.txt` pins scikit-learn 1.6.1, the version the shipped model was trained with, and that version has no Python 3.14 builds.

```bash
git clone <this repo>
cd spam-checker
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at http://localhost:8501. The trained model (`model.joblib`) ships with the repo, so there is nothing to download or train.

### Check your own mail

1. **Create an app password.** Gmail needs one for IMAP:
   1. Turn on 2-Step Verification for your Google account if it isn't on already.
   2. Go to https://myaccount.google.com/apppasswords, create a password named "Spam Checker", and copy the 16 characters.
   (Yahoo and iCloud have the same feature under their account security settings.)
2. In the app's **My inbox (IMAP)** tab, pick your provider, enter your email address and the app password, and click **Connect**.
3. Pick a folder (try both your Inbox and `[Gmail]/Spam`), choose how many recent messages to check, and click **Check messages**.
4. Pick any message under **Why did the model decide that?** to see the words that pushed it toward spam or ham.

You can delete the app password afterwards at the same page.

**Not supported:** Outlook.com / Hotmail. Microsoft no longer allows password logins over IMAP and requires OAuth, which is outside this project's scope.

### No login? Use the demo

The **Demo emails** tab classifies 12 sample emails bundled in `demo_emails/`, so you can try the app without entering any credentials.

## Rebuilding the model (optional)

```bash
python data/download.py     # about 25 MB: SpamAssassin + Enron-Spam into data/
python train.py             # compares models, picks a threshold, saves model.joblib
python evaluate.py          # writes metrics and charts to results/
```

To include your own mail, put messages into `data/own/spam/` and `data/own/ham/` before running `train.py`. Both `.eml` files (one email each) and `.mbox` files (many emails, such as `Spam.mbox` from [Google Takeout](https://takeout.google.com)) work. In Gmail, open a message, click the ⋮ menu, and choose **Download message**. In most desktop mail apps you can drag a message into a folder. These folders are git-ignored, so your mail never ends up in the repo. By default all of your own emails are used as a test set of recent mail (`OWN_TEST_FRACTION = 1.0` in `dataset.py`). With a few hundred, set it to `0.2` so 80% go into training, where each counts 5x.

## Report experiments (optional)

The speed, memory and adversarial-attack numbers in the report come from two scripts with extra dependencies:

```bash
pip install -r requirements-experiments.txt   # adds psutil and adversarial-robustness-toolbox
python report/scripts/benchmark.py
python report/scripts/art_attack.py
```

These are not needed to run the app.

## How it works

| Step | File | What happens |
| --- | --- | --- |
| Data collection | `data/download.py` | Downloads the public corpora. See `data/README.md` for sources and citations. |
| Preprocessing | `preprocess.py` | Keeps only the subject and body (HTML stripped), lowercases, and replaces links, email addresses, dates, domains, numbers, and `$` with tokens, so the model learns patterns rather than 2004-era details. |
| Loading and splitting | `dataset.py` | Removes duplicates, then does a stratified 80/20 train/test split with a fixed seed. |
| Training | `train.py` | 5-fold cross-validation over Naive Bayes and logistic regression settings, keeping the better one (logistic regression won); picks the spam threshold (0.575) so under 1% of real mail is flagged. |
| Evaluation | `evaluate.py` | Held-out test split, a cross-corpus test (train on Enron, test on SpamAssassin), and your held-out recent mail. |
| Mail access | `mail_client.py` | Read-only IMAP over TLS with certificate and host-name checks: `select(readonly=True)` and `BODY.PEEK[]`. |
| App | `app.py`, `classifier.py` | Streamlit interface, predictions, and per-message explanations. |

Design decisions and the reasons for them are logged in `DECISIONS.md`.

## Known shortcomings

- **Very small set of our own mail.** We collected only 38 spam emails from one personal inbox (Google Takeout). That is far too few: one wrong verdict moves the score on it by about 3 points, and one inbox doesn't represent spam in general. Ideally this would be hundreds of emails from many people. Because of the small size, these emails are used only for testing, not training, so the model learns entirely from public data.
- **Old training data.** The public corpora are from 2002-2006, and modern spam (crypto scams, phishing, image-heavy marketing) looks different. `evaluate.py` measures this gap, but with 38 test emails the measurement itself is rough.
- **Large drop on recent spam.** The model catches 98.6% of spam in the public test split but only 71% (27 of 38) of our recent spam, a 27.5-point drop in recall. This is the clearest evidence of the age gap in the training data.
- **Poor transfer between corpora.** Trained on Enron alone, the model flags 56% of SpamAssassin's real mail as spam. Enron's normal mail is one company's business email, so the model learns "doesn't look like Enron business mail" rather than "looks like spam". Training on both corpora fixes this within the public data, but it shows how much the results depend on the kind of normal mail in the training set.
- **False-positive target slightly missed.** The cutoff was chosen so that at most 1% of normal mail would be flagged, but on the test split 1.1% was. The cutoff is tuned on training data, so a small overshoot on new data is expected.
- **Modern false positives are hard to measure.** The false-positive rate on recent mail can only be measured if normal emails are added to `data/own/ham/`. Without them, the recent-mail test only shows how much spam is caught.
- **A demo false positive.** One of the 12 demo emails, a plain library due-date reminder, is flagged as spam (probability 0.61). Short automated notices with words like "account" and "online" look like spam to a model trained on 2000s mail.
- **Pinned library version.** The saved model only loads reliably with the scikit-learn version it was trained with (1.6.1), which limits the Python versions the app supports.
- **Enron has no headers.** To keep the two corpora consistent, the model ignores sender, routing and other header information that real spam filters rely on heavily.
- **Text only, English only.** Images, attachments and non-English mail are ignored.
- **Login limits.** Only providers that accept app passwords over IMAP work (Gmail, Yahoo, iCloud, most others). Outlook.com needs OAuth and isn't supported, and Google could restrict app passwords in future.
- **Not adaptive.** The model doesn't learn from the user's corrections; retraining is a manual step.
