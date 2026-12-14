"""Safeguards around the model: input checks, warnings, and display fields.

Scoring itself goes only through model_api.score_bytes(). Nothing here changes a score or verdict.
"""
import email
import html
from email import policy

from features import STYLE_RE, TAG_RE, _parts
from imap_fetch import MAX_BYTES
from model_api import score_bytes

PREVIEW_CHARS = 3000

FEATURE_LABELS = {
    "body_offer_per_1k_words": "Offer words per 1,000 words",
    "has_html": "Has an HTML part",
    "html_tag_density": "HTML tags per 1,000 characters",
    "upper_ratio": "Share of capital letters",
    "n_urls": "Number of links",
    "n_url_hosts": "Number of different link sites",
    "subject_offer_terms": "Offer words in the subject",
    "url_ip_host": "Link to a bare IP address",
    "subject_exclaims": "Exclamation marks in the subject",
    "obfuscated_tokens": "Words mixing letters and digits",
}


def check(raw, model):
    """Check one message. raw is the message bytes, or None if it was too large to download."""
    out = {"raw": raw, "sender": "", "subject": "", "preview": "", "unusual": [], "warnings": []}

    if raw is None or len(raw) > MAX_BYTES:
        return _unscored(out, "the message is larger than 10 MB")
    try:
        msg = email.message_from_bytes(raw, policy=policy.default)
        # Empty and non-email input has no From header, and the model would still score it.
        if "from" not in (key.lower() for key in msg.keys()):
            return _unscored(out, "this does not look like an email (no From line)")
    except Exception:
        return _unscored(out, "the message could not be parsed")

    out["sender"] = _header(msg, "From")
    out["subject"] = _header(msg, "Subject")
    out["preview"] = _preview(msg)

    try:
        result = score_bytes(raw, model)
    except Exception:
        return _unscored(out, "the message could not be parsed")
    if result["status"] != "scored":
        return _unscored(out, result["reason"])

    out.update(status="scored", score=result["score"], verdict=result["verdict"],
               features=result["features"])
    out["unusual"] = [
        f"{FEATURE_LABELS[name]}: {value:.3g} (95% of legitimate mail is at or below "
        f"{model.ref[name]['p95']:.3g})"
        for name, value in result["features"].items() if value > model.ref[name]["p95"]
    ]
    links = result["features"]["n_urls"]
    if links > model.ref["n_urls"]["p95"]:
        out["warnings"].append(
            f"This message has an unusually large number of links ({links}). Adding links can lower "
            "the spam score, so check this message yourself.")
    return out


def _unscored(out, reason):
    out.update(status="unscored", reason=reason, verdict="could not check", score=None)
    return out


def _header(msg, name):
    try:
        return str(msg.get(name, "") or "")
    except Exception:
        return ""


def _preview(msg):
    """Plain text only, so that viewing a message never loads anything from the internet."""
    try:
        plain, markup, _ = _parts(msg)
        text = plain if plain.strip() else html.unescape(TAG_RE.sub(" ", STYLE_RE.sub(" ", markup)))
    except Exception:
        return ""
    return text.strip()[:PREVIEW_CHARS]
