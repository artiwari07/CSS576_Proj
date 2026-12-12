"""Final model, in two stages enforced by the script itself.

tune   Grid search on TRAIN, scored on VALIDATION. Selection metric, fixed in
       advance: spam F1 on validation. Writes tuning_log.csv and
       frozen_config.json. Also runs a control: within SpamAssassin, with ham
       cut to the same count as the cross-source training set (351).
       Refuses to run once test has been scored.
final  Refits the frozen config on TRAIN, scores TEST once, writes
       test_result.json. Refuses to run twice, and refuses if features.csv or
       splits_final.csv changed since tuning.

Run from the project root:
  python src/train_model.py tune
  python src/train_model.py final
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_recall_fscore_support)

FEATURES = "data/processed/features.csv"
SPLITS = "data/processed/splits_final.csv"
LOG = "data/processed/tuning_log.csv"
FROZEN = "data/processed/frozen_config.json"
RESULT = "data/processed/test_result.json"
PREDICTIONS = "data/processed/test_predictions.csv"
CONTROL_HAM = 351

KEEP = ["body_offer_per_1k_words", "has_html", "html_tag_density", "upper_ratio",
        "n_urls", "n_url_hosts", "subject_offer_terms", "url_ip_host",
        "subject_exclaims", "obfuscated_tokens"]

GRID = [{"learning_rate": lr, "max_leaf_nodes": ml, "max_iter": mi, "weighting": w}
        for lr in (0.03, 0.1) for ml in (15, 31) for mi in (100, 300)
        for w in ("cell", "none")]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load():
    df = pd.read_csv(FEATURES)
    return df[df["split"].isin(["train", "val", "test"])]


def cell_weights(train, scheme):
    # Each (source, label) cell gets equal total weight. "none" is unweighted.
    if scheme == "none":
        return None
    cell = train["source"] + "|" + train["label"]
    inv = 1.0 / cell.map(cell.value_counts())
    return (inv / inv.mean()).to_numpy()


def fit(train, cfg):
    clf = HistGradientBoostingClassifier(
        learning_rate=cfg["learning_rate"], max_leaf_nodes=cfg["max_leaf_nodes"],
        max_iter=cfg["max_iter"], early_stopping=False, random_state=0)
    clf.fit(train[KEEP].astype(float), train["label"],
            sample_weight=cell_weights(train, cfg["weighting"]))
    return clf


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, labels=["spam", "ham"], zero_division=0)
    return {"acc": accuracy_score(y, pred),
            "bal_acc": balanced_accuracy_score(y, pred),
            "spam_precision": p[0], "spam_recall": r[0], "spam_f1": f[0],
            "ham_precision": p[1], "ham_recall": r[1]}


def best_threshold(tr):
    # Same search as baselines.py, so the baseline is identical.
    x = tr["body_offer_per_1k_words"].to_numpy()
    y = (tr["label"] == "spam").astype(int).to_numpy()
    best_t, best_f = None, -1.0
    for t in np.unique(np.quantile(x, np.linspace(0, 1, 201))):
        f = f1_score(y, (x > t).astype(int), zero_division=0)
        if f > best_f:
            best_t, best_f = t, f
    return best_t


def line(name, m):
    print(f"{name:44} acc {m['acc']:.3f}  bal {m['bal_acc']:.3f}  "
          f"spam P {m['spam_precision']:.3f} R {m['spam_recall']:.3f} F1 {m['spam_f1']:.3f}")


def tune():
    if os.path.exists(RESULT):
        raise SystemExit("test has already been scored. The model is frozen; tuning is closed.")
    df = load()
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    y_va = va["label"].to_numpy()

    rows, best = [], None
    print("== grid search, scored on validation (selection: spam F1)")
    for cfg in GRID:
        clf = fit(tr, cfg)
        m = metrics(y_va, clf.predict(va[KEEP].astype(float)))
        rows.append({**cfg, **{f"val_{k}": round(float(v), 4) for k, v in m.items()}})
        line(str(cfg), m)
        if best is None or m["spam_f1"] > best[0]:
            best = (m["spam_f1"], cfg)
    pd.DataFrame(rows).to_csv(LOG, index=False)
    chosen = best[1]
    print(f"\nchosen: {chosen}  (val spam F1 {best[0]:.3f})")

    print("\n== control, validation only: within SpamAssassin, ham cut to "
          f"{CONTROL_HAM} rows to match the cross-source training set")
    sa_tr = tr[tr["source"] == "spamassassin"]
    sub = pd.concat([sa_tr[sa_tr["label"] == "spam"],
                     sa_tr[sa_tr["label"] == "ham"].sample(n=CONTROL_HAM, random_state=0)])
    sa_va = va[va["source"] == "spamassassin"]
    ctrl = fit(sub, chosen)
    m = metrics(sa_va["label"].to_numpy(), ctrl.predict(sa_va[KEEP].astype(float)))
    line("within_sa, ham-matched (validation)", m)
    print("   compare with the cross-source to_sa run: bal_acc 0.800, spam recall 0.677")

    frozen = {
        "config": chosen,
        "selection_metric": "spam F1 on validation, fixed before the final run",
        "keep_features": KEEP,
        "training_rows": "train split only; no refit on validation",
        "features_sha256": sha256(FEATURES),
        "splits_sha256": sha256(SPLITS),
    }
    with open(FROZEN, "w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2)
    print(f"\nwrote {LOG} and {FROZEN}")
    print("Test has not been opened. Next: python src/train_model.py final")


def final():
    if os.path.exists(RESULT):
        raise SystemExit("test has already been scored. Do not rescore; report the existing result.")
    if not os.path.exists(FROZEN):
        raise SystemExit("run tuning first: python src/train_model.py tune")
    with open(FROZEN, encoding="utf-8") as f:
        frozen = json.load(f)
    if sha256(FEATURES) != frozen["features_sha256"] or sha256(SPLITS) != frozen["splits_sha256"]:
        raise SystemExit("features or splits changed since tuning. Re-tune and state this in the report.")

    df = load()
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    y = te["label"].to_numpy()
    clf = fit(tr, frozen["config"])
    pred = clf.predict(te[KEEP].astype(float))

    majority = tr.groupby("source")["label"].agg(lambda s: s.value_counts().idxmax()).to_dict()
    src_pred = te["source"].map(majority).to_numpy()
    t = best_threshold(tr)
    one = np.where(te["body_offer_per_1k_words"].to_numpy() > t, "spam", "ham")
    sa = (te["source"] == "spamassassin").to_numpy()

    by_source = {}
    for src in sorted(te["source"].unique()):
        m = (te["source"] == src).to_numpy()
        by_source[src] = {"n": int(m.sum()),
                          "correct": float(accuracy_score(y[m], pred[m]))}

    result = {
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
        "one_feature_threshold_from_train": float(t),
        "features_sha256": frozen["features_sha256"],
        "splits_sha256": frozen["splits_sha256"],
    }
    pd.DataFrame({"row_id": te["row_id"], "source": te["source"],
                  "label": y, "pred": pred}).to_csv(PREDICTIONS, index=False)
    with open(RESULT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))

    print(f"== TEST (scored once): {len(te)} rows, counts {result['test_counts']}\n")
    line("model", result["model"])
    line("model, within SpamAssassin", result["model_within_spamassassin"])
    line("baseline always_spam", result["baseline_always_spam"])
    line("baseline source_majority", result["baseline_source_majority"])
    line("baseline one_feature", result["baseline_one_feature"])
    line("baseline one_feature, within SpamAssassin", result["baseline_one_feature_within_spamassassin"])
    print("\nper source (accuracy):")
    for src, v in by_source.items():
        print(f"   {src:14} n={v['n']:5}  correct {v['correct']:.3f}")
    print(f"\nwrote {RESULT}, {PREDICTIONS}")
    print("The model is now frozen. Do not change it based on these numbers.")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("tune", "final"):
        raise SystemExit("usage: python src/train_model.py tune | final")
    if sys.argv[1] == "tune":
        tune()
    else:
        final()
