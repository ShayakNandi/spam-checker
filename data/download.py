"""Download the public training data into data/spamassassin/ and data/enron/.

Run from the project folder:  python data/download.py
Needs about 25 MB of downloads. Safe to run again: finished parts are skipped.
"""
import sys
import tarfile
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).parent

SPAMASSASSIN_URL = "https://spamassassin.apache.org/old/publiccorpus/"
SPAMASSASSIN_FILES = [
    "20030228_easy_ham.tar.bz2",
    "20030228_easy_ham_2.tar.bz2",
    "20030228_hard_ham.tar.bz2",
    "20030228_spam.tar.bz2",
    "20050311_spam_2.tar.bz2",
]

# Enron-Spam "preprocessed" version (Metsis et al., 2006). The first URL is a
# mirror at UW-Madison; the second is the original AUEB location.
ENRON_URLS = [
    "https://research.cs.wisc.edu/zhu/s/TTP/nlp/data/enron-spam/",
    "http://www.aueb.gr/users/ion/data/enron-spam/preprocessed/",
]
ENRON_FILES = [f"enron{i}.tar.gz" for i in range(1, 7)]


def download(urls, filename, dest_dir):
    """Try each base URL until one works. Returns the downloaded file path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename
    if target.exists() and target.stat().st_size > 0:
        return target
    for base in urls:
        try:
            print(f"  downloading {base}{filename}")
            with urllib.request.urlopen(base + filename, timeout=60) as response:
                target.write_bytes(response.read())
            return target
        except Exception as error:
            print(f"    failed: {error}")
    raise RuntimeError(f"Could not download {filename}. Download it by hand into {dest_dir}/ and run again.")


def extract(archive, dest_dir):
    """Unpack an archive once (a marker file remembers it was done)."""
    marker = dest_dir / f".{archive.name}.done"
    if marker.exists():
        return
    print(f"  extracting {archive.name}")
    with tarfile.open(archive) as tar:
        if sys.version_info >= (3, 12):
            tar.extractall(dest_dir, filter="data")  # blocks unsafe paths inside the archive
        else:
            safe = [m for m in tar.getmembers()
                    if m.isfile() or m.isdir()
                    if not (m.name.startswith("/") or ".." in Path(m.name).parts)]
            tar.extractall(dest_dir, members=safe)
    marker.touch()


def main():
    print("SpamAssassin public corpus:")
    sa_dir = DATA_DIR / "spamassassin"
    for name in SPAMASSASSIN_FILES:
        extract(download([SPAMASSASSIN_URL], name, sa_dir / "archives"), sa_dir)

    print("Enron-Spam (preprocessed):")
    enron_dir = DATA_DIR / "enron"
    for name in ENRON_FILES:
        extract(download(ENRON_URLS, name, enron_dir / "archives"), enron_dir)

    sa_count = sum(1 for p in sa_dir.glob("*/*") if p.is_file() and p.name != "cmds" and "archives" not in p.parts)
    enron_count = sum(1 for p in enron_dir.glob("enron*/*/*") if p.is_file())
    print(f"Done: {sa_count} SpamAssassin files, {enron_count} Enron files.")
    print("Next: python train.py")


if __name__ == "__main__":
    main()
