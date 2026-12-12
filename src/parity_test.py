"""Parity test: the app path must reproduce the model's inputs.

A  offline: extract(raw) matches the saved features.csv values for the 10 model inputs.
B  app path: each message is converted to CRLF (as IMAP delivers it), then the app's
   normalization and extraction must match the saved values.
C  score: the app's score (score_bytes on the CRLF bytes) must equal the score the model
   gives the saved feature values directly.

Coverage: a random sample of TRAIN messages, plus every kept message that contains CRLF
line endings. A and B check features on all of them, including test messages. C scores
TRAIN messages only, so this script never scores the test set. No labels or metrics are computed.

Run from the project root: python src/parity_test.py
"""
import csv
import hashlib
import random
from collections import Counter

import pandas as pd

from build_features import load_raw
from features import extract
from model_api import KEEP, Model, features_for, normalize, score_bytes

FEATS = "data/processed/features.csv"
SPLITS = "data/processed/splits_final.csv"
MESSAGES = "data/processed/messages_raw.csv"
N_RANDOM = 200
SEED = 0
TOL = 1e-9


def to_crlf(raw):
    return normalize(raw).replace(b"\n", b"\r\n")


def same(a, b):
    return a is not None and b is not None and abs(float(a) - float(b)) <= TOL


with open(FEATS, newline="", encoding="utf-8") as f:
    feats = {r["row_id"]: r for r in csv.DictReader(f)}
with open(SPLITS, newline="", encoding="utf-8") as f:
    split_of = {r["row_id"]: r["split"] for r in csv.DictReader(f)}
with open(MESSAGES, newline="", encoding="utf-8") as f:
    messages = [r for r in csv.DictReader(f) if r["row_id"] in feats]

train_ids = sorted((r["row_id"] for r in messages if split_of[r["row_id"]] == "train"), key=int)
random_ids = set(random.Random(SEED).sample(train_ids, N_RANDOM))

model = Model()
boxes = {}
selected, crlf_ids = [], []
for m in messages:
    raw = load_raw(m, boxes)
    if hashlib.sha256(raw).hexdigest() != m["raw_sha256"]:
        raise SystemExit(f"row {m['row_id']}: bytes do not match raw_sha256")
    has_crlf = b"\r\n" in raw
    if has_crlf:
        crlf_ids.append(m["row_id"])
    if has_crlf or m["row_id"] in random_ids:
        selected.append((m, raw))

if not crlf_ids:
    raise SystemExit("no kept message contains CRLF, so the CRLF check cannot run. "
                     "Expected at least one (see crlf_audit.py).")

bad_a, bad_b = Counter(), Counter()
score_diffs, unscored, scored_train = [], 0, 0
for m, raw in selected:
    rid = m["row_id"]
    trained = {k: feats[rid][k] for k in KEEP}

    offline = extract(raw)
    for k in KEEP:
        if not same(offline[k], trained[k]):
            bad_a[k] += 1

    crlf_bytes = to_crlf(raw)
    app = features_for(crlf_bytes)
    for k in KEEP:
        if not same(app[k], trained[k]):
            bad_b[k] += 1

    if split_of[rid] == "test":
        continue  # C scores training messages only; the test set is never scored here
    scored_train += 1
    x = pd.DataFrame([[float(trained[k]) for k in KEEP]], columns=KEEP)
    direct = round(float(model.clf.predict_proba(x)[0, model.spam_col]), 4)
    result = score_bytes(crlf_bytes, model)
    if result["status"] != "scored":
        unscored += 1
    else:
        score_diffs.append(abs(result["score"] - direct))

max_diff = max(score_diffs, default=0.0)
crlf_split = Counter(split_of[r] for r in crlf_ids)

print(f"messages with CRLF line endings: {len(crlf_ids)} (by split: {dict(crlf_split)})")
print(f"messages checked: {len(selected)} "
      f"({N_RANDOM} random training messages plus all CRLF messages; overlaps counted once)\n")
print(f"A. offline extract vs saved features: {sum(bad_a.values())} mismatched values")
for k, n in bad_a.items():
    print(f"     {k}: {n}")
print(f"B. app path on CRLF bytes vs saved features: {sum(bad_b.values())} mismatched values")
for k, n in bad_b.items():
    print(f"     {k}: {n}")
print(f"C. app score vs direct model score (training messages only, n={scored_train}): max difference {max_diff:.6f}, unscored {unscored}")

if sum(bad_a.values()):
    raise SystemExit("FAIL A: the offline path does not reproduce the saved features")
if sum(bad_b.values()):
    raise SystemExit("FAIL B: the app path changes model inputs. Do not run the app until resolved.")
if unscored or max_diff > TOL:
    raise SystemExit("FAIL C: the app score differs from the model score on saved features")
print("\nPASS: offline and app paths reproduce the model inputs, including CRLF messages")
