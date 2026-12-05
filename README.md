# Spam Checker

A machine-learning spam filter that connects to your real mailbox. Log in with an app password, pick a folder, and see a spam or ham verdict for each recent email, along with the words that drove each decision. The app is **read-only**: it never moves, deletes, or marks your mail as read, and your password is only kept in memory while the app runs.

- **Model:** TF-IDF word and word-pair features + Multinomial Naive Bayes (logistic regression compared during training)
- **Training data:** SpamAssassin public corpus + Enron-Spam, plus optional emails from your own inbox
- **App:** Streamlit web app on your own computer, using Python's `imaplib`

## Quick start (grader)

Requires **Python 3.11 or newer** (tested on 3.13).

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

To include your own mail, save messages as `.eml` files into `data/own/spam/` and `data/own/ham/` before running `train.py`. In Gmail, open a message, click the ⋮ menu, and choose **Download message**. In most desktop mail apps you can drag a message into a folder. These folders are git-ignored, so your mail never ends up in the repo. Your emails count 5x in training, and 20% of them are held back as a test set of recent mail.

## How it works

| Step | File | What happens |
| --- | --- | --- |
| Data collection | `data/download.py` | Downloads the public corpora. See `data/README.md` for sources and citations. |
| Preprocessing | `preprocess.py` | Keeps only the subject and body (HTML stripped), lowercases, and replaces links, email addresses, dates, domains, numbers, and `$` with tokens, so the model learns patterns rather than 2004-era details. |
| Loading and splitting | `dataset.py` | Removes duplicates, then does a stratified 80/20 train/test split with a fixed seed. |
| Training | `train.py` | 5-fold cross-validation over Naive Bayes and logistic regression settings; picks the spam threshold so under 1% of real mail is flagged. |
| Evaluation | `evaluate.py` | Held-out test split, a cross-corpus test (train on Enron, test on SpamAssassin), and your held-out recent mail. |
| Mail access | `mail_client.py` | Read-only IMAP: `select(readonly=True)` and `BODY.PEEK[]`. |
| App | `app.py`, `classifier.py` | Streamlit interface, predictions, and per-message explanations. |

Design decisions and the reasons for them are logged in `DECISIONS.md`.

## Limitations

- The public corpora are from 2002-2006, so modern spam can look different. `evaluate.py` measures this gap using your own recent mail.
- English text only. Images and attachments are ignored.
- Only providers that accept app passwords over IMAP (Gmail, Yahoo, iCloud, most others).
