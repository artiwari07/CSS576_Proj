"""Final test evaluation, run ONCE. Deployed model: gradient boosting, frozen config,
threshold frozen on validation. Saves the model and metadata for the app, and writes
test_result.json, which blocks any further test scoring.
Supersedes train_model.py final, which must not be run.
Run from the project root: python src/final_eval.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import sklearn

from train_model import (FEATURES, FROZEN, KEEP, PREDICTIONS, RESULT, SPLITS,
                         best_threshold, fit, load, metrics, sha256)

THRESH = "data/processed/frozen_threshold.json"
MODEL = "models/spam_gb.joblib"
META = "models/spam_gb_meta.json"

if os.path.exists(RESULT):
    raise SystemExit(f"{RESULT} exists. Do not rescore; report the existing result.")
for path in (FROZEN, THRESH):
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}; run tuning and threshold_select.py first")
with open(FROZEN, encoding="utf-8") as f:
    frozen = json.load(f)
with open(THRESH, encoding="utf-8") as f:
    thr = json.load(f)
if sha256(FEATURES) != frozen["features_sha256"] or sha256(SPLITS) != frozen["splits_sha256"]:
    raise SystemExit("features or splits changed since tuning")
if thr["features_sha256"] != frozen["features_sha256"]:
    raise SystemExit("threshold was chosen for a different feature set")

df = load()
tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
y = te["label"].to_numpy()
sa = (te["source"] == "spamassassin").to_numpy()

clf = fit(tr, frozen["config"])
spam_col = list(clf.classes_).index("spam")
score = clf.predict_proba(te[KEEP].astype(float))[:, spam_col]
t = thr["threshold"]
pred = np.where(score >= t, "spam", "ham")

os.makedirs("models", exist_ok=True)
joblib.dump(clf, MODEL)
with open(META, "w", encoding="utf-8") as f:
    json.dump({
        "model": "HistGradientBoostingClassifier",
        "features": KEEP,
        "classes": list(clf.classes_),
        "spam_score_column": spam_col,
        "threshold": t,
        "score_note": "uncalibrated spam score; not a verified probability",
        "config": frozen["config"],
        "features_sha256": frozen["features_sha256"],
        "splits_sha256": frozen["splits_sha256"],
        "sklearn_version": sklearn.__version__,
    }, f, indent=2)

majority = tr.groupby("source")["label"].agg(lambda s: s.value_counts().idxmax()).to_dict()
src_pred = te["source"].map(majority).to_numpy()
one_t = best_threshold(tr)
one = np.where(te["body_offer_per_1k_words"].to_numpy() > one_t, "spam", "ham")

by_source = {}
for src in sorted(te["source"].unique()):
    m = (te["source"] == src).to_numpy()
    by_source[src] = {"n": int(m.sum()), "correct": float((pred[m] == y[m]).mean())}

result = {
    "threshold": t,
    "config": frozen["config"],
    "test_rows": int(len(te)),
    "test_counts": {k: int(v) for k, v in te["label"].value_counts().items()},
    "model": metrics(y, pred),
    "model_within_spamassassin": metrics(y[sa], pred[sa]),
    "model_by_source": by_source,
    "baseline_always_spam": metrics(y, np.array(["spam"] * len(te))),
    "baseline_source_majority": metrics(y, src_pred),
    "baseline_one_feature": metrics(y, one),
    "baseline_one_feature_within_spamassassin": metrics(y[sa], one[sa]),
    "features_sha256": frozen["features_sha256"],
    "splits_sha256": frozen["splits_sha256"],
}
pd.DataFrame({"row_id": te["row_id"], "source": te["source"], "label": y,
              "spam_score": score.round(4), "pred": pred}).to_csv(PREDICTIONS, index=False)
with open(RESULT, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))


def line(name, m):
    print(f"{name:42} acc {m['acc']:.3f}  bal {m['bal_acc']:.3f}  "
          f"spam P {m['spam_precision']:.3f} R {m['spam_recall']:.3f} F1 {m['spam_f1']:.3f}  "
          f"ham R {m['ham_recall']:.3f}")


print(f"== TEST (scored once) at threshold {t:.2f}: {len(te)} rows, {result['test_counts']}\n")
line("model", result["model"])
line("model, within SpamAssassin", result["model_within_spamassassin"])
line("baseline always_spam", result["baseline_always_spam"])
line("baseline source_majority", result["baseline_source_majority"])
line("baseline one_feature", result["baseline_one_feature"])
line("baseline one_feature, within SA", result["baseline_one_feature_within_spamassassin"])
print("\nper source (accuracy):")
for src, v in by_source.items():
    print(f"   {src:14} n={v['n']:5}  correct {v['correct']:.3f}")
print(f"\nsaved {MODEL} and {META}")
print(f"wrote {RESULT} and {PREDICTIONS}")
