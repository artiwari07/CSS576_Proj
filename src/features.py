"""Feature extraction from raw RFC 822 bytes.

Stateless: nothing is fit on data here. The same function runs on training
messages and on messages fetched over IMAP. Scalers and imputers are fit on
the training split only, in the training step.

Deliberately excluded (reasons go in the feature cards): sender domain, list
headers (List-*, Archived-At, Precedence), DKIM presence, Return-Path,
Delivered-To, X-Original-To, Received count, Date year. These identify where a
message was collected or when it was sent, not what it says.
"""
import email
import ipaddress
import math
import re
from email import policy
from urllib.parse import urlsplit

FEATURES = [
    "n_defects", "subject_missing", "date_missing",
    "log_body_chars", "has_html", "html_tag_density", "n_attachments",
    "n_urls", "n_url_hosts", "url_ip_host",
    "upper_ratio", "subject_exclaims",
    "subject_offer_terms", "body_offer_per_1k_words",
    "obfuscated_tokens", "subject_body_overlap",
]

# Written before any feature was evaluated. Omits "unsubscribe" and "remove",
# which appear in legitimate list footers and would act as a source signal.
OFFER_TERMS = [
    "free", "prize", "winner", "won", "cash", "offer", "urgent", "act now",
    "limited time", "click here", "guarantee", "credit", "loan", "mortgage",
    "viagra", "pills", "casino", "million", "congratulations", "discount",
    "earn", "income", "gift card", "points", "expire", "no obligation",
    "risk-free", "order now", "special promotion",
]
OFFER_RE = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in OFFER_TERMS) + r")\b", re.I)
URL_RE = re.compile(r"https?://[^\s<>\"'()\[\]]+", re.I)
STYLE_RE = re.compile(r"<(style|script)\b.*?</\1\s*>", re.I | re.S)
TAG_RE = re.compile(r"<[A-Za-z!/][^>]*>")
TOKEN_RE = re.compile(r"[A-Za-z0-9]{8,}")
WORD_RE = re.compile(r"[a-z]+")
LONG_WORD_RE = re.compile(r"[a-z]{4,}")


def _header(msg, name):
    try:
        value = msg.get(name)
    except Exception:
        value = next((v for k, v in msg.raw_items() if k.lower() == name.lower()), None)
    return str(value).strip() if value is not None else ""


def _has_header(msg, name):
    return any(k.lower() == name.lower() for k, _ in msg.raw_items())


def _parts(msg):
    plain, html, n_att = [], [], 0
    for part in msg.walk():
        if part.is_multipart():
            continue
        if part.get_filename() or part.get_content_disposition() == "attachment":
            n_att += 1
            continue
        ctype = part.get_content_type()
        if ctype not in ("text/plain", "text/html"):
            continue
        try:
            text = part.get_content()
        except Exception:
            text = (part.get_payload(decode=True) or b"").decode("utf-8", "replace")
        if not isinstance(text, str):
            text = str(text)
        (html if ctype == "text/html" else plain).append(text)
    return "\n".join(plain), "\n".join(html), n_att


def _host(url):
    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


def _is_ip(host):
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def extract(raw: bytes) -> dict:
    """Return one value per feature, plus parse_ok. None means the feature could not be computed."""
    out = {name: None for name in FEATURES}
    out["parse_ok"] = 0
    try:
        msg = email.message_from_bytes(raw, policy=policy.default)
    except Exception:
        return out
    out["parse_ok"] = 1
    out["n_defects"] = len(msg.defects)

    subject = _header(msg, "Subject")
    out["subject_missing"] = int(subject == "")
    out["date_missing"] = int(not _has_header(msg, "Date"))

    plain, html, out["n_attachments"] = _parts(msg)
    visible = plain if plain.strip() else TAG_RE.sub(" ", STYLE_RE.sub(" ", html))
    out["log_body_chars"] = round(math.log1p(len(visible)), 4)
    out["has_html"] = int(bool(html.strip()))
    out["html_tag_density"] = round(1000 * len(TAG_RE.findall(html)) / len(html), 3) if html else 0.0

    urls = URL_RE.findall(plain + " " + html)
    hosts = {h for h in (_host(u) for u in urls) if h}
    out["n_urls"] = len(urls)
    out["n_url_hosts"] = len(hosts)
    out["url_ip_host"] = int(any(_is_ip(h) for h in hosts))

    letters = re.findall(r"[A-Za-z]", subject + " " + visible)
    out["upper_ratio"] = round(sum(c.isupper() for c in letters) / len(letters), 4) if letters else 0.0
    out["subject_exclaims"] = subject.count("!")
    out["subject_offer_terms"] = len(OFFER_RE.findall(subject))

    n_words = len(WORD_RE.findall(visible.lower()))
    hits = len(OFFER_RE.findall(visible))
    out["body_offer_per_1k_words"] = round(1000 * hits / max(n_words, 1), 3)

    no_urls = URL_RE.sub(" ", subject + " " + visible)
    out["obfuscated_tokens"] = sum(
        1 for t in TOKEN_RE.findall(no_urls)
        if any(c.isdigit() for c in t) and any(c.isalpha() for c in t)
    )

    subj_words = set(LONG_WORD_RE.findall(subject.lower()))
    body_words = set(LONG_WORD_RE.findall(visible[:2000].lower()))
    out["subject_body_overlap"] = (
        round(len(subj_words & body_words) / len(subj_words), 4) if subj_words else 0.0
    )
    return out
