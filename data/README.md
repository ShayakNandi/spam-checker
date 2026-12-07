# Training data

`download.py` fills `spamassassin/` and `enron/` from the public sources below. `own/` is for your own mail and is optional.

## Public corpora (chosen Dec 5, 2026)

| Folder | Source | Files | Messages |
| --- | --- | --- | --- |
| `spamassassin/` | https://spamassassin.apache.org/old/publiccorpus/ | `20030228_easy_ham.tar.bz2`, `20030228_easy_ham_2.tar.bz2`, `20030228_hard_ham.tar.bz2`, `20030228_spam.tar.bz2`, `20050311_spam_2.tar.bz2` (about 6.6 MB) | about 6,000 raw emails, about 31% spam |
| `enron/` | http://www.aueb.gr/users/ion/data/enron-spam/ (preprocessed), mirror: https://research.cs.wisc.edu/zhu/s/TTP/nlp/data/enron-spam/ | `enron1.tar.gz` ... `enron6.tar.gz` (about 17 MB) | 33,716 emails (17,171 spam, 16,545 ham), each `Subject:` line + body |

Labels come from folder names: SpamAssassin `*spam*` folders are spam, `*ham*` are ham; Enron `enronN/spam/` and `enronN/ham/`.
Skip SpamAssassin's `cmds` index files. Never send these messages into a live mail system.

## Your own mail

- `own/spam/`: spam from your own Spam/Junk folder, as `.eml` files or an `.mbox` file (e.g. `Spam.mbox` from Google Takeout).
- `own/ham/`: optional real mail from your inbox, same formats.

Both folders can be empty. `own/` is git-ignored. By default all of it is used as a recent real-world test set (see `OWN_TEST_FRACTION` in `dataset.py`).

## Citations

- Apache SpamAssassin Project. SpamAssassin Public Corpus. https://spamassassin.apache.org/old/publiccorpus/
- V. Metsis, I. Androutsopoulos and G. Paliouras. "Spam Filtering with Naive Bayes - Which Naive Bayes?" CEAS 2006.
