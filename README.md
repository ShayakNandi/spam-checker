# Spam Checker

University of Washington Bothell, CSS576A Final Project.

A spam filter that connects to your mailbox over IMAP and labels each recent email as spam or ham, with the words behind each verdict. It is read-only: it never moves, deletes or marks mail as read, and your password stays in memory only while the app runs.

Model: TF-IDF features with logistic regression, trained on the SpamAssassin and Enron-Spam corpora. Evaluation, limitations and design choices are covered in the [report](report/report.pdf).

## Setup

Requires Python 3.9 to 3.13.

```bash
git clone <this repo>
cd spam-checker
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The trained model ships with the repo, so there is nothing to download or train.

## Check your own mail

1. Create an app password. For Gmail, turn on 2-Step Verification, then go to https://myaccount.google.com/apppasswords and create one. Yahoo and iCloud have the same feature in their security settings.
2. In the **My inbox (IMAP)** tab, pick your provider, enter your email address and app password, and click **Connect**.
3. Pick a folder (for example Inbox or `[Gmail]/Spam`), choose how many messages to check, and click **Check messages**.
4. Pick a message under **Why did the model decide that?** to see which words drove the verdict.

Outlook.com and Hotmail aren't supported, because they don't allow password logins over IMAP.

No login? The **Demo emails** tab classifies 12 bundled sample emails.

## Rebuild the model (optional)

```bash
python data/download.py     # SpamAssassin + Enron-Spam (about 25 MB)
python train.py             # saves model.joblib
python evaluate.py          # writes metrics and charts to results/
```

To add your own mail, put `.eml` or `.mbox` files (such as `Spam.mbox` from Google Takeout) in `data/own/spam/` or `data/own/ham/` before training. These folders are git-ignored.

## Report experiments (optional)

```bash
pip install -r requirements-experiments.txt
python report/scripts/benchmark.py
python report/scripts/art_attack.py
```

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit app |
| `mail_client.py` | Read-only IMAP access over verified TLS |
| `classifier.py` | Loads the model, predicts, explains verdicts |
| `preprocess.py` | Turns an email into clean text |
| `dataset.py` | Loads and splits the training data |
| `train.py`, `evaluate.py` | Training and evaluation |
| `data/download.py` | Downloads the public corpora (sources in `data/README.md`) |
| `report/` | Final report and experiment scripts |
| `DECISIONS.md` | Log of design decisions |
