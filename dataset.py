"""Load the training data and split it the same way every time.

Folder layout (see data/README.md):
  data/spamassassin/<folder>/<files>   folder name contains 'spam' or 'ham'
  data/enron/enronN/spam|ham/<files>
  data/own/spam|ham/*.eml              optional, your own mail
"""
import mailbox
import random
from pathlib import Path

from preprocess import email_to_text, enron_to_text

SEED = 42
# Share of your own mail (data/own/) held out for testing. We only have 37 of
# our own emails, so all of them are used as a recent real-world test set and
# none for training (see DECISIONS.md #20). With a few hundred, use 0.2 instead.
OWN_TEST_FRACTION = 1.0
DATA_DIR = Path(__file__).parent / "data"
SKIP_NAMES = {"cmds", "README.txt", "README.md", ".gitkeep", ".DS_Store"}


def _files(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.name not in SKIP_NAMES)


def load_spamassassin(data_dir=DATA_DIR):
    rows = []
    for folder in sorted((data_dir / "spamassassin").glob("*")):
        if not folder.is_dir() or folder.name == "archives":  # skip the downloaded .tar.bz2 files
            continue
        label = 1 if "spam" in folder.name else 0
        for path in _files(folder):
            rows.append({"text": email_to_text(path.read_bytes()), "label": label, "source": "spamassassin"})
    return rows


def load_enron(data_dir=DATA_DIR):
    rows = []
    for label_name, label in (("spam", 1), ("ham", 0)):
        for folder in sorted((data_dir / "enron").glob(f"enron*/{label_name}")):
            for path in _files(folder):
                rows.append({"text": enron_to_text(path.read_bytes()), "label": label, "source": "enron"})
    return rows


def read_own_emails(folder):
    """Raw bytes of every email in a folder: .eml files (one email each) and
    .mbox files (many emails each, e.g. Spam.mbox from Google Takeout)."""
    emails = []
    for path in _files(folder):
        if path.suffix.lower() == ".mbox":
            emails += [message.as_bytes() for message in mailbox.mbox(path)]
        else:
            emails.append(path.read_bytes())
    return emails


def load_own(data_dir=DATA_DIR):
    rows = []
    for label_name, label in (("spam", 1), ("ham", 0)):
        for raw in read_own_emails(data_dir / "own" / label_name):
            rows.append({"text": email_to_text(raw), "label": label, "source": "own"})
    return rows


def remove_duplicates(rows):
    seen, unique = set(), []
    for row in rows:
        if row["text"] not in seen:
            seen.add(row["text"])
            unique.append(row)
    return unique


def split(rows, test_fraction=0.2, seed=SEED):
    """Stratified split: the same share of spam goes to train and test."""
    rng = random.Random(seed)
    train, test = [], []
    for label in (0, 1):
        group = [r for r in rows if r["label"] == label]
        rng.shuffle(group)
        n_test = round(len(group) * test_fraction)
        test += group[:n_test]
        train += group[n_test:]
    return train, test


def load_all(data_dir=DATA_DIR):
    """Return {'public_train', 'public_test', 'own_train', 'own_test'} lists of rows."""
    public = remove_duplicates(load_spamassassin(data_dir) + load_enron(data_dir))
    own = remove_duplicates(load_own(data_dir))
    public_train, public_test = split(public)
    own_train, own_test = split(own, test_fraction=OWN_TEST_FRACTION)
    return {"public_train": public_train, "public_test": public_test,
            "own_train": own_train, "own_test": own_test}
