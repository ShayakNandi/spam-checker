"""Read-only IMAP access to a mailbox.

We open folders with readonly=True and fetch with BODY.PEEK[], so the app
never marks mail as read, moves it, or deletes it.
"""
import email
import imaplib
import re
import ssl

try:  # certifi's up-to-date CA list (installed with streamlit); avoids missing-certificate errors on some Macs
    import certifi
    _CA_FILE = certifi.where()
except ImportError:
    _CA_FILE = None

from preprocess import decode_subject

PROVIDERS = {
    "Gmail": "imap.gmail.com",
    "Yahoo": "imap.mail.yahoo.com",
    "iCloud": "imap.mail.me.com",
    "Other": "",
}

LIST_LINE_RE = re.compile(r'\((?P<flags>[^)]*)\) (?P<delim>"[^"]*"|NIL) (?P<name>.+)')


def connect(host, username, password, port=993):
    """Log in over TLS, checking the server's certificate and host name.

    Raises imaplib.IMAP4.error if the login is refused and
    ssl.SSLCertVerificationError if the server's certificate can't be trusted.
    """
    context = ssl.create_default_context(cafile=_CA_FILE)  # verifies certificate and host name
    conn = imaplib.IMAP4_SSL(host, port, ssl_context=context, timeout=30)
    conn.login(username, password)
    return conn


def parse_folder_line(line):
    """b'(\\HasNoChildren) "/" "[Gmail]/Spam"' -> '[Gmail]/Spam' (None for folders you can't open)."""
    match = LIST_LINE_RE.match(line.decode("utf-8", errors="replace"))
    if not match or "\\Noselect" in match.group("flags"):
        return None
    return match.group("name").strip().strip('"')


def list_folders(conn):
    status, lines = conn.list()
    if status != "OK":
        return ["INBOX"]
    folders = [name for name in (parse_folder_line(line) for line in lines if line) if name]
    return sorted(folders, key=lambda f: (f.upper() != "INBOX", "spam" not in f.lower() and "junk" not in f.lower(), f))


def guess_spam_folder(folders):
    for folder in folders:
        if "spam" in folder.lower() or "junk" in folder.lower():
            return folder
    return None


def fetch_recent(conn, folder, count=50):
    """Return up to `count` newest messages as dicts with raw bytes and display headers."""
    status, _ = conn.select(f'"{folder}"', readonly=True)
    if status != "OK":
        raise RuntimeError(f"Could not open folder {folder}")
    status, data = conn.uid("search", None, "ALL")
    uids = data[0].split()[-count:] if status == "OK" and data and data[0] else []
    if not uids:
        return []
    status, data = conn.uid("fetch", b",".join(uids).decode(), "(BODY.PEEK[])")
    messages = []
    for item in data:
        if isinstance(item, tuple) and len(item) == 2:
            raw = item[1]
            msg = email.message_from_bytes(raw)
            messages.append({
                "raw": raw,
                "from": decode_subject(msg.get("From")),
                "subject": decode_subject(msg.get("Subject")) or "(no subject)",
                "date": msg.get("Date", ""),
            })
    messages.reverse()  # newest first
    return messages
