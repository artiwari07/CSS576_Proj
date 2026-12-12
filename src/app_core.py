"""Shared core for the app and the parity test. Both call score_bytes(), so there is one scoring path.
Corrections store features and a hash of the raw message, never the subject, sender, or body.
"""
import hashlib
import imaplib
import json
import os
import sqlite3
from datetime import datetime, timezone

import joblib
import pandas as pd
import sklearn

from features import extract

MODEL = "models/spam_gb.joblib"
META = "models/spam_gb_meta.json"
THRESH = "data/processed/frozen_threshold.json"
HAM_REF = "models/ham_reference.json"
DB = "data/corrections.db"

KEEP = ["body_offer_per_1k_words", "has_html", "html_tag_density", "upper_ratio",
        "n_urls", "n_url_hosts", "subject_offer_terms", "url_ip_host",
        "subject_exclaims", "obfuscated_tokens"]


def normalize(raw: bytes) -> bytes:
    # IMAP delivers CRLF line endings. Training bytes may not match, so parity_test.py checks this.
    return raw.replace(b"\r\n", b"\n")


def features_for(raw: bytes) -> dict:
    return extract(normalize(raw))


class Model:
    def __init__(self):
        self.clf = joblib.load(MODEL)
        with open(META, encoding="utf-8") as f:
            self.meta = json.load(f)
        with open(THRESH, encoding="utf-8") as f:
            self.threshold = json.load(f)["threshold"]
        with open(HAM_REF, encoding="utf-8") as f:
            self.ref = json.load(f)
        if self.meta["features"] != KEEP:
            raise RuntimeError("model features differ from the app's KEEP list")
        if self.meta["threshold"] != self.threshold:
            raise RuntimeError("threshold differs between the model metadata and the frozen file")
        if self.meta["sklearn_version"] != sklearn.__version__:
            raise RuntimeError(f"scikit-learn is {sklearn.__version__}; the model was saved with "
                               f"{self.meta['sklearn_version']}. Install that version.")
        self.spam_col = self.meta["spam_score_column"]
        self.version = "gb-" + self.meta["features_sha256"][:8]


def score_bytes(raw: bytes, model: Model) -> dict:
    f = features_for(raw)
    if not f["parse_ok"] or any(f[k] is None for k in KEEP):
        return {"status": "unscored", "reason": "message could not be parsed"}
    x = pd.DataFrame([[float(f[k]) for k in KEEP]], columns=KEEP)
    raw_score = float(model.clf.predict_proba(x)[0, model.spam_col])
    return {
        "status": "scored",
        "score": round(raw_score, 4),
        "verdict": "suspected spam" if raw_score >= model.threshold else "not flagged",
        "features": {k: f[k] for k in KEEP},
        "unusual": [
            f"{k} = {f[k]} (above the legitimate-mail 95th percentile of {model.ref[k]['p95']})"
            for k in KEEP if f[k] > model.ref[k]["p95"]
        ],
    }


def fetch_recent(host, user, password, folder="INBOX", n=20):
    """Read-only fetch. EXAMINE and BODY.PEEK leave the \\Seen flags unchanged."""
    m = imaplib.IMAP4_SSL(host)
    try:
        m.login(user, password)
        typ, _ = m.select(folder, readonly=True)
        if typ != "OK":
            raise RuntimeError(f"cannot open folder {folder}")
        _, data = m.search(None, "ALL")
        ids = data[0].split()[-n:]
        out = []
        for i in reversed(ids):
            _, resp = m.fetch(i, "(BODY.PEEK[])")
            raw = next(part[1] for part in resp if isinstance(part, tuple))
            out.append((i.decode(), raw))
        return out
    finally:
        try:
            m.logout()
        except Exception:
            pass


def open_db():
    os.makedirs("data", exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS corrections (
        id INTEGER PRIMARY KEY, created_utc TEXT, message_key TEXT,
        model_version TEXT, threshold REAL, score REAL, predicted TEXT,
        user_label TEXT, features_json TEXT)""")
    con.commit()
    return con


def record_correction(con, raw, result, user_label, model):
    con.execute(
        "INSERT INTO corrections (created_utc, message_key, model_version, threshold, "
        "score, predicted, user_label, features_json) VALUES (?,?,?,?,?,?,?,?)",
        (datetime.now(timezone.utc).isoformat(), hashlib.sha256(raw).hexdigest(),
         model.version, model.threshold, result["score"], result["verdict"],
         user_label, json.dumps(result["features"])))
    con.commit()
