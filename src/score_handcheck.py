"""Score the blind hand-check: how often does the folder label disagree with my reading?

Reads
  data/processed/handcheck_sample.csv   my_verdict filled in by hand
  data/processed/handcheck_key.csv      folder label and split for each sample_id
Writes
  data/processed/handcheck_disagreements.csv   rows to review, with the notes
"""
import csv
import math
from collections import Counter

SAMPLE = "data/processed/handcheck_sample.csv"
KEY = "data/processed/handcheck_key.csv"
OUT = "data/processed/handcheck_disagreements.csv"
VALID = {"spam", "ham"}
EXPECTED = 120
Z = 1.96


def sid(value):
    # Spreadsheet apps drop leading zeros ("001" becomes "1"), so IDs are
    # compared as integers rather than as text.
    return int(str(value).strip())


def wilson(k, n):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + Z * Z / n
    center = (p + Z * Z / (2 * n)) / denom
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


with open(SAMPLE, newline="", encoding="utf-8") as f:
    sample = list(csv.DictReader(f))
with open(KEY, newline="", encoding="utf-8") as f:
    key = {sid(r["sample_id"]): r for r in csv.DictReader(f)}

ids = [sid(r["sample_id"]) for r in sample]
if len(sample) != EXPECTED:
    raise SystemExit(f"sample has {len(sample)} rows, expected {EXPECTED}")
if len(set(ids)) != len(ids):
    raise SystemExit("sample has duplicate sample_id values")
missing = [i for i in ids if i not in key]
if missing:
    raise SystemExit(f"{len(missing)} sample_ids not in key, e.g. {missing[:5]}")
unused = [i for i in key if i not in set(ids)]
if unused:
    raise SystemExit(f"{len(unused)} key rows have no sample row, e.g. {unused[:5]}")

bad = [(r["sample_id"], r["my_verdict"]) for r in sample
       if (r["my_verdict"] or "").strip().lower() not in VALID]
if bad:
    raise SystemExit(f"{len(bad)} rows lack a valid verdict (spam or ham), e.g. {bad[:5]}")

n = Counter()
wrong = Counter()
disagreements = []
for r in sample:
    k = key[sid(r["sample_id"])]
    group = (k["source"], k["label"])
    n[group] += 1
    verdict = r["my_verdict"].strip().lower()
    if verdict != k["label"]:
        wrong[group] += 1
        disagreements.append({
            "sample_id": sid(r["sample_id"]), "source": k["source"], "label": k["label"],
            "my_verdict": verdict, "split": k["split"], "row_id": k["row_id"],
            "subject": r["subject"], "notes": r["notes"],
        })

print("all 120 sample rows matched to the key\n")
print(f"{'source':14} {'label':5} {'n':>3} {'wrong':>5} {'rate':>7}  95% Wilson CI")
for group in sorted(n):
    lo, hi = wilson(wrong[group], n[group])
    rate = wrong[group] / n[group]
    print(f"{group[0]:14} {group[1]:5} {n[group]:>3} {wrong[group]:>5} {rate:>7.1%}  [{lo:.1%}, {hi:.1%}]")

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(disagreements[0].keys()) if disagreements else ["sample_id"])
    w.writeheader()
    w.writerows(disagreements)
print(f"\n{len(disagreements)} disagreements written to {OUT}")
