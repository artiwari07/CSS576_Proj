"""Model-side scoring module. No IMAP, UI, or storage code lives here.

Contract for the app:
  model = load_model()                  once at startup
  result = score_bytes(raw, model)      raw: message bytes, any line endings
  result["status"] is "scored" or "unscored" (with a reason)
  scored results contain: score, verdict, features, unusual

Frozen, the app must not change them: the model file, the threshold, and KEEP.
"""
import json

import joblib
import pandas as pd
import sklearn

from features import extract

MODEL = "models/spam_gb.joblib"
META = "models/spam_gb_meta.json"
HAM_REF = "models/ham_reference.json"

KEEP = ["body_offer_per_1k_words", "has_html", "html_tag_density", "upper_ratio",
        "n_urls", "n_url_hosts", "subject_offer_terms", "url_ip_host",
        "subject_exclaims", "obfuscated_tokens"]


def normalize(raw: bytes) -> bytes:
    # IMAP returns CRLF line endings; training used LF. parity_test.py checks whether this matters.
    return raw.replace(b"\r\n", b"\n")


def features_for(raw: bytes) -> dict:
    return extract(normalize(raw))


class Model:
    def __init__(self):
        self.clf = joblib.load(MODEL)
        with open(META, encoding="utf-8") as f:
            self.meta = json.load(f)
        with open(HAM_REF, encoding="utf-8") as f:
            self.ref = json.load(f)
        if self.meta["features"] != KEEP:
            raise RuntimeError("model features differ from KEEP")
        if self.meta["sklearn_version"] != sklearn.__version__:
            raise RuntimeError(f"scikit-learn {sklearn.__version__} is installed; the model needs "
                               f"{self.meta['sklearn_version']}")
        self.threshold = self.meta["threshold"]
        self.spam_col = self.meta["spam_score_column"]
        self.version = "gb-" + self.meta["features_sha256"][:8]


def load_model():
    return Model()


def score_bytes(raw: bytes, model: Model) -> dict:
    f = features_for(raw)
    if not f["parse_ok"] or any(f[k] is None for k in KEEP):
        return {"status": "unscored", "reason": "message could not be parsed"}
    x = pd.DataFrame([[float(f[k]) for k in KEEP]], columns=KEEP)
    score = float(model.clf.predict_proba(x)[0, model.spam_col])
    return {
        "status": "scored",
        "score": round(score, 4),
        "verdict": "suspected spam" if score >= model.threshold else "not flagged",
        "features": {k: f[k] for k in KEEP},
        "unusual": [f"{k} = {f[k]} (legitimate-mail 95th percentile: {model.ref[k]['p95']})"
                    for k in KEEP if f[k] > model.ref[k]["p95"]],
    }
