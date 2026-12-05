"""Turn an email into clean text for the model.

The same functions are used for training and for the live app, so the model
always sees text prepared the same way.

We only use the subject and the body, never other headers. The Enron corpus
has no headers, and headers carry the most era-specific details (old servers,
old domains), which would hurt the model on modern mail.
"""
import email
import html
import re
from email.header import decode_header, make_header

MAX_BODY_CHARS = 20000  # very long emails are cut so one message can't dominate

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b")
DATE_RE = re.compile(
    r"\b(\d{1,4}[/-]\d{1,2}[/-]\d{1,4}"  # 12/05/2026, 2004-03-01
    r"|(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}(st|nd|rd|th)?,? \d{4}"  # march 1, 2004
    r"|\d{1,2} (jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* \d{4})\b",  # 1 march 2004
    re.IGNORECASE,
)
DOMAIN_RE = re.compile(r"\b[a-z0-9-]+(\.[a-z0-9-]+)*\.(com|net|org|edu|gov|biz|info|co|uk|de|ru|cn|io|us)\b")
NUMBER_RE = re.compile(r"\d+([.,]\d+)*")
TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")


def clean_text(subject, body):
    """Lowercase and replace dated details (links, numbers, dates...) with tokens."""
    text = (subject or "") + " \n " + (body or "")[:MAX_BODY_CHARS]
    text = html.unescape(text).lower()
    text = URL_RE.sub(" URLTOKEN ", text)
    text = EMAIL_RE.sub(" EMAILTOKEN ", text)
    text = DATE_RE.sub(" DATETOKEN ", text)
    text = DOMAIN_RE.sub(" DOMAINTOKEN ", text)
    text = text.replace("$", " DOLLARTOKEN ")
    text = NUMBER_RE.sub(" NUMTOKEN ", text)
    return SPACE_RE.sub(" ", text).strip()


def decode_subject(raw_subject):
    """Decode headers like '=?utf-8?b?...?=' into normal text."""
    if not raw_subject:
        return ""
    try:
        return str(make_header(decode_header(raw_subject)))
    except Exception:
        return str(raw_subject)


def html_to_text(html_text):
    html_text = re.sub(r"(?is)<(script|style).*?</\1>", " ", html_text)
    return TAG_RE.sub(" ", html_text)


def get_body(msg):
    """Return the plain-text body. Falls back to HTML with the tags removed."""
    plain_parts, html_parts = [], []
    for part in msg.walk():
        if part.is_multipart() or part.get_filename():  # skip containers and attachments
            continue
        content_type = part.get_content_type()
        if content_type not in ("text/plain", "text/html"):
            continue
        payload = part.get_payload(decode=True) or b""
        charset = part.get_content_charset() or "latin-1"
        try:
            text = payload.decode(charset, errors="replace")
        except LookupError:  # unknown charset name
            text = payload.decode("latin-1", errors="replace")
        (plain_parts if content_type == "text/plain" else html_parts).append(text)
    if plain_parts:
        return "\n".join(plain_parts)
    return html_to_text("\n".join(html_parts))


def parse_email(raw_bytes):
    """Parse raw email bytes (as stored in .eml files or fetched over IMAP)."""
    return email.message_from_bytes(raw_bytes)


def email_to_text(raw_bytes):
    """Raw email (bytes) -> clean text for the model."""
    msg = parse_email(raw_bytes)
    return clean_text(decode_subject(msg.get("Subject")), get_body(msg))


def enron_to_text(raw_bytes):
    """Enron-Spam 'preprocessed' files: first line is 'Subject: ...', the rest is the body."""
    text = raw_bytes.decode("latin-1", errors="replace")
    first_line, _, body = text.partition("\n")
    subject = first_line[len("Subject:"):] if first_line.startswith("Subject:") else first_line
    return clean_text(subject, body)
