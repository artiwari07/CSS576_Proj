"""Does CRLF->LF normalization change any feature, across every kept message?
The parity test sampled only messages without CRLF, so it cannot show how
messages that natively contain CRLF are handled. Read-only.
Run from the project root: python src/crlf_audit.py
"""
import csv
from collections import Counter

from build_features import load_raw
from features import FEATURES, extract
from model_api import normalize

with open("data/processed/splits_final.csv", newline="", encoding="utf-8") as f:
    kept = {r["row_id"] for r in csv.DictReader(f)}
with open("data/processed/messages_raw.csv", newline="", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["row_id"] in kept]

total, crlf, changed, per_feature = Counter(), Counter(), Counter(), Counter()
boxes = {}
for m in rows:
    key = (m["source"], m["label"])
    total[key] += 1
    raw = load_raw(m, boxes)
    if b"\r\n" not in raw:
        continue
    crlf[key] += 1
    a, b = extract(raw), extract(normalize(raw))
    diff = [k for k in FEATURES if a[k] != b[k]]
    if diff:
        changed[key] += 1
        per_feature.update(diff)

print(f"{'source':14} {'label':5} {'total':>6} {'with CRLF':>10} {'features changed':>17}")
for key in sorted(total):
    print(f"{key[0]:14} {key[1]:5} {total[key]:>6} {crlf[key]:>10} {changed[key]:>17}")
print(f"\nmessages where normalization changes at least one feature: {sum(changed.values())}")
for k, n in per_feature.most_common():
    print(f"   {k}: {n}")
