"""Local records: a log of decisions and the user's corrections.

Neither table stores the subject, sender, or body. A message is identified by a hash of its bytes.
"""
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

DEFAULT_DB = "data/corrections.db"


def _connect():
    path = os.environ.get("SPAMCHECK_DB", DEFAULT_DB)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("""CREATE TABLE IF NOT EXISTS corrections (
        id INTEGER PRIMARY KEY, created_utc TEXT, message_key TEXT,
        model_version TEXT, threshold REAL, score REAL, predicted TEXT,
        user_label TEXT, features_json TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS decisions (
        id INTEGER PRIMARY KEY, created_utc TEXT, message_key TEXT,
        model_version TEXT, threshold REAL, score REAL, verdict TEXT, source TEXT)""")
    return con


def _now():
    return datetime.now(timezone.utc).isoformat()


def message_key(raw):
    return None if raw is None else hashlib.sha256(raw).hexdigest()


def log_decisions(checked, model, source):
    with closing(_connect()) as con, con:
        con.executemany(
            "INSERT INTO decisions (created_utc, message_key, model_version, threshold, score, "
            "verdict, source) VALUES (?,?,?,?,?,?,?)",
            [(_now(), message_key(c["raw"]), model.version, model.threshold, c["score"], c["verdict"], source)
             for c in checked])


def record_correction(item, user_label, model):
    """item is a scored result from checker.check(); user_label is "spam" or "not spam"."""
    with closing(_connect()) as con, con:
        con.execute(
            "INSERT INTO corrections (created_utc, message_key, model_version, threshold, score, "
            "predicted, user_label, features_json) VALUES (?,?,?,?,?,?,?,?)",
            (_now(), message_key(item["raw"]), model.version, item["threshold"], item["score"],
             item["verdict"], user_label, json.dumps(item["features"])))


def load_reviews():
    """The user's answer for each reviewed message: {message_key: "spam" or "not spam"}."""
    with closing(_connect()) as con:
        return dict(con.execute("SELECT message_key, user_label FROM corrections ORDER BY id"))


def delete_review(raw):
    with closing(_connect()) as con, con:
        con.execute("DELETE FROM corrections WHERE message_key = ?", (message_key(raw),))
