"""Blind hand-check sample: 30 random kept messages per (source, label).

Reads only rows that survived dedup and conflict exclusion (splits.csv).
Writes
  data/processed/handcheck_sample.csv   what you read; no label
  data/processed/handcheck_key.csv      label and split per sample_id

Fill in my_verdict (spam or ham) in the sample file before opening the key.
"""
import csv
import random
import re

MESSAGES = "data/processed/messages_raw.csv"
SPLITS = "data/processed/splits.csv"
SAMPLE = "data/processed/handcheck_sample.csv"
KEY = "data/processed/handcheck_key.csv"
PER_GROUP = 30
SEED = 576
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+")


def clean(text, limit):
    return EMAIL.sub("<addr>", text or "").replace("\n", " ")[:limit]


with open(SPLITS, newline="", encoding="utf-8") as f:
    split_of = {r["row_id"]: r["split"] for r in csv.DictReader(f)}

with open(MESSAGES, newline="", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["row_id"] in split_of]

groups = {}
for r in rows:
    groups.setdefault((r["source"], r["label"]), []).append(r)

rng = random.Random(SEED)
picked = []
for key in sorted(groups):
    pool = groups[key]
    picked += [(key, r) for r in rng.sample(pool, min(PER_GROUP, len(pool)))]
rng.shuffle(picked)

with open(SAMPLE, "w", newline="", encoding="utf-8") as s, \
     open(KEY, "w", newline="", encoding="utf-8") as k:
    sw, kw = csv.writer(s), csv.writer(k)
    sw.writerow(["sample_id", "subject", "body_snippet", "my_verdict", "notes"])
    kw.writerow(["sample_id", "source", "label", "split", "row_id"])
    for i, ((source, label), r) in enumerate(picked, 1):
        sid = f"{i:03d}"
        sw.writerow([sid, clean(r["subject"], 150), clean(r["body_text"], 500), "", ""])
        kw.writerow([sid, source, label, split_of[r["row_id"]], r["row_id"]])

print(f"kept rows available: {len(rows)}")
for key in sorted(groups):
    print(f"  {key}: pool={len(groups[key])} sampled={min(PER_GROUP, len(groups[key]))}")
print(f"wrote {len(picked)} messages to {SAMPLE}")
