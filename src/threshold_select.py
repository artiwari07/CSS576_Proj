"""Choose the spam threshold on VALIDATION only. Favors catching spam.

Fixed rule, set before any test result exists:
  spam recall on validation >= 0.95 overall
  spam recall on validation >= 0.95 within SpamAssassin
Among thresholds meeting both, pick the highest (fewest false alarms).
If none meets both, the script stops. Revisit the targets before any test run.

Model: gradient boosting, frozen config, cell weights, trained on TRAIN only.
Writes data/processed/threshold_table.csv and data/processed/frozen_threshold.json
Run from the project root: python src/threshold_select.py
"""
import json

import numpy as np
import pandas as pd

from train_model import FEATURES, FROZEN, KEEP, SPLITS, fit, load, sha256

TARGET_OVERALL = 0.95
TARGET_SA = 0.95
TABLE = "data/processed/threshold_table.csv"
OUT = "data/processed/frozen_threshold.json"

with open(FROZEN, encoding="utf-8") as f:
    frozen = json.load(f)
if sha256(FEATURES) != frozen["features_sha256"] or sha256(SPLITS) != frozen["splits_sha256"]:
    raise SystemExit("features or splits changed since tuning")

df = load()
tr = df[df["split"] == "train"]
va = df[df["split"] == "val"].reset_index(drop=True)
clf = fit(tr, frozen["config"])
spam_col = list(clf.classes_).index("spam")
p = clf.predict_proba(va[KEEP].astype(float))[:, spam_col]
y = (va["label"] == "spam").to_numpy()
sa = (va["source"] == "spamassassin").to_numpy()

rows = []
for t in np.round(np.arange(0.01, 1.00, 0.01), 2):
    flag = p >= t
    tp_all = (flag & y).sum()
    tp_sa = (flag & y & sa).sum()
    rows.append({
        "threshold": t,
        "recall_all": tp_all / y.sum(),
        "recall_sa": tp_sa / (y & sa).sum(),
        "precision_all": tp_all / max(flag.sum(), 1),
        "precision_sa": tp_sa / max((flag & sa).sum(), 1),
        "false_alarm_rate_all": (flag & ~y).sum() / (~y).sum(),
        "false_alarm_rate_sa": (flag & ~y & sa).sum() / (~y & sa).sum(),
    })
table = pd.DataFrame(rows)
table.to_csv(TABLE, index=False)

print(f"validation: {len(va)} rows, spam {y.sum()}, within SpamAssassin spam {(y & sa).sum()}\n")
print(table[table["threshold"].round(2).isin(np.round(np.arange(0.05, 1.0, 0.05), 2))]
      .round(3).to_string(index=False))

ok = table[(table["recall_all"] >= TARGET_OVERALL) & (table["recall_sa"] >= TARGET_SA)]
if ok.empty:
    raise SystemExit("no threshold meets both recall targets on validation. Stop and revisit the targets before any test run.")
chosen = ok.iloc[-1]
print(f"\nchosen threshold: {chosen['threshold']:.2f} (highest meeting both targets)")
print(chosen.round(3).to_string())

with open(OUT, "w", encoding="utf-8") as f:
    json.dump({
        "threshold": float(chosen["threshold"]),
        "rule": f"highest threshold with recall >= {TARGET_OVERALL} overall and >= {TARGET_SA} within SpamAssassin, on validation",
        "validation_at_threshold": {k: round(float(v), 4) for k, v in chosen.items() if k != "threshold"},
        "config": frozen["config"],
        "features_sha256": frozen["features_sha256"],
        "splits_sha256": frozen["splits_sha256"],
    }, f, indent=2)
print(f"\nwrote {TABLE} and {OUT}")
print("Next: python src/final_eval.py (run once)")
