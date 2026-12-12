"""Per-feature percentiles of TRAIN legitimate mail. Used only for the 'unusual compared
with legitimate mail' note in the app. It is not a model input, and it does not explain the score.
Run from the project root: python src/make_ham_reference.py
"""
import json
import os

import pandas as pd

from model_api import KEEP

df = pd.read_csv("data/processed/features.csv")
ham = df[(df["split"] == "train") & (df["label"] == "ham")]
ref = {k: {"p50": float(ham[k].quantile(0.5)), "p95": float(ham[k].quantile(0.95))} for k in KEEP}
os.makedirs("models", exist_ok=True)
with open("models/ham_reference.json", "w", encoding="utf-8") as f:
    json.dump(ref, f, indent=2)
for k in KEEP:
    print(f"{k:28} p50 {ref[k]['p50']:8.3f}  p95 {ref[k]['p95']:8.3f}")
print(f"\nfrom {len(ham)} train ham rows; wrote models/ham_reference.json")
