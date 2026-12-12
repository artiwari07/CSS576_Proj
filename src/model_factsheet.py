"""Prints the model-section numbers for the report from saved artifacts. Reads only.
Run from the project root: python src/model_factsheet.py > data/processed/factsheet.txt
"""
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict


def sha(path):
    if not os.path.exists(path):
        return "MISSING"
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def show(name, m):
    print(f"   {name:40} acc {m['acc']:.3f}  bal {m['bal_acc']:.3f}  "
          f"spam P {m['spam_precision']:.3f} R {m['spam_recall']:.3f} F1 {m['spam_f1']:.3f}  "
          f"ham R {m['ham_recall']:.3f}")


print("== artifact hashes (sha256)")
for path in ["data/processed/splits_final.csv", "data/processed/features.csv",
             "data/processed/frozen_config.json", "data/processed/frozen_threshold.json",
             "models/spam_gb.joblib", "models/spam_gb_meta.json",
             "data/processed/test_result.json"]:
    print(f"   {sha(path)}  {path}")

print("\n== split counts (after dedup, conflicts, near-duplicates)")
split = load_rows("data/processed/splits_final.csv")
counts = Counter((r["split"], r["source"], r["label"]) for r in split)
for key in sorted(counts):
    print(f"   {key}: {counts[key]}")

print("\n== date ranges (per split and source)")
spans = defaultdict(list)
for r in split:
    if r["time"]:
        spans[(r["split"], r["source"])].append(r["time"][:10])
for key in sorted(spans):
    print(f"   {key}: {min(spans[key])} to {max(spans[key])}  (n with dates {len(spans[key])})")

print("\n== removals")
for label, path in [("exact body duplicates", "data/processed/removed_body_duplicates.csv"),
                    ("label-conflict rows", "data/processed/excluded_label_conflicts.csv"),
                    ("near-duplicates", "data/processed/removed_near_duplicates.csv")]:
    if not os.path.exists(path):
        print(f"   {label}: file missing")
        continue
    rows = load_rows(path)
    per = Counter((r["source"], r["label"]) for r in rows)
    print(f"   {label}: {len(rows)}")
    for key in sorted(per):
        print(f"      {key}: {per[key]}")

print("\n== tuning (validation)")
log = load_rows("data/processed/tuning_log.csv")
f1 = [float(r["val_spam_f1"]) for r in log]
print(f"   configurations searched: {len(log)}")
print(f"   validation spam F1 range: {min(f1):.4f} to {max(f1):.4f}")
print(f"   chosen config: {load_json('data/processed/frozen_config.json')['config']}")
print(f"   threshold: {load_json('models/spam_gb_meta.json')['threshold']} "
      "(highest threshold with recall >= 0.95 overall and within SpamAssassin, on validation)")

print("\n== test result (scored once)")
t = load_json("data/processed/test_result.json")
print(f"   test rows {t['test_rows']}, counts {t['test_counts']}")
show("model", t["model"])
show("model, within SpamAssassin", t["model_within_spamassassin"])
for name in ["baseline_always_spam", "baseline_source_majority", "baseline_one_feature",
             "baseline_one_feature_within_spamassassin"]:
    show(name, t[name])
print("   per-source accuracy:")
for src, v in t["model_by_source"].items():
    print(f"      {src:14} n={v['n']:5}  correct {v['correct']:.3f}")

print("\n== ham flagged as spam (test)")
pred = load_rows("data/processed/test_predictions.csv")
ham = [r for r in pred if r["label"] == "ham"]
for src in sorted({r["source"] for r in ham}):
    s = [r for r in ham if r["source"] == src]
    rate = sum(r["pred"] == "spam" for r in s) / len(s)
    print(f"   {src:14} {rate:.3f} (n={len(s)})")
