"""Safeguards around the model: input checks, warnings, and display fields.

A message's score and verdict come only from model_api.score_bytes(), and nothing here changes them.
explain() turns what stands out in a message into plain sentences for the user.
"""
import email
import html
from email import policy

import pandas as pd

from features import STYLE_RE, TAG_RE, _parts
from imap_fetch import MAX_BYTES
from model_api import KEEP, score_bytes

PREVIEW_CHARS = 3000
MIN_CHANGE = 0.02  # a smaller change in the score does not count as raising it

# How to say each sign to a user. {n} is the count found in the message.
SIGNS = {
    "body_offer_per_1k_words": "Uses sales words such as \u201cfree\u201d, \u201cprize\u201d or \u201coffer\u201d",
    "subject_offer_terms": "The subject line uses sales words",
    "subject_exclaims": "The subject line has exclamation marks",
    "upper_ratio": "A lot of the text is in capital letters",
    "url_ip_host": "A link goes to a number address instead of a website name",
    "n_urls": "Contains many links ({n})",
    "n_url_hosts": "Links to several different websites ({n})",
    "obfuscated_tokens": "Has odd words that mix letters and numbers",
    "has_html": "Is laid out like a web page, which is common in spam",
    "html_tag_density": "Has heavy web-page formatting",
}

# The sensitivity slider, from least to most strict: name, cutoff (None = the model's own threshold),
# then the share of legitimate mail flagged and of spam caught at that cutoff on the test set
# (results/test_predictions.csv). The cutoff changes only what the app flags, never a score.
LEVELS = {
    "Relaxed": (0.90, "0.8%", "92.5%"),
    "Balanced": (0.50, "6.0%", "97.7%"),
    "Default": (None, "22.8%", "99.0%"),
    "Strictest": (0.07, "37.8%", "99.8%"),
}


def apply_cutoff(item, cutoff, model):
    """Return the item with its verdict at the chosen cutoff."""
    if item["status"] != "scored" or cutoff == model.threshold:
        return {**item, "threshold": model.threshold}  # keep the model's own verdict
    verdict = "suspected spam" if item["score"] >= cutoff else "not flagged"
    return {**item, "verdict": verdict, "threshold": cutoff}


def check(raw, model):
    """Check one message. raw is the message bytes, or None if it was too large to download."""
    out = {"raw": raw, "sender": "", "subject": "", "preview": "", "warnings": []}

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
    links = result["features"]["n_urls"]
    if links > model.ref["n_urls"]["p95"]:
        out["warnings"].append(
            f"This message has an unusually large number of links ({links}). Spam is sometimes padded "
            "with links to slip through, so check it carefully.")
    return out


def explain(item, model):
    """Signs of spam in a scored message, as plain sentences, strongest first.

    A sign is a feature whose value is above what is typical (median) of legitimate mail and that
    either raises this message's score (the score drops if the typical value is put in its place)
    or is higher than in 95% of legitimate mail. These are clues, not the model's full reasoning.
    """
    features, ref = item["features"], model.ref
    rows = [{**features, name: ref[name]["p50"]} for name in KEEP]
    scores = model.clf.predict_proba(pd.DataFrame(rows, columns=KEEP).astype(float))[:, model.spam_col]
    drop = {name: item["score"] - float(score) for name, score in zip(KEEP, scores)}
    signs = [name for name in KEEP
             if features[name] > ref[name]["p50"]
             and (drop[name] >= MIN_CHANGE or features[name] > ref[name]["p95"])]
    signs.sort(key=lambda name: -drop[name])
    return [SIGNS[name].format(n=features[name]) for name in signs]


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
