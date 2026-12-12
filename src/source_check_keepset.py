"""Source-prediction check, all 16 features vs the proposed 10-feature keep set.
Fit on train, report on validation. Diagnostic only; nothing is tuned.
Reads data/processed/features.csv
"""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

NON_FEATURE = {"row_id", "split", "label", "source", "parse_ok"}
DROPPED = {"log_body_chars", "subject_body_overlap", "date_missing",
           "subject_missing", "n_attachments", "n_defects"}

df = pd.read_csv("data/processed/features.csv")
all_feats = [c for c in df.columns if c not in NON_FEATURE]
keep_feats = [c for c in all_feats if c not in DROPPED]
tr = df[df["split"] == "train"]
va = df[df["split"] == "val"]
majority = va["source"].value_counts(normalize=True).max()
print(f"chance: majority-class {majority:.3f}, uniform over 3 sources {1/3:.3f}\n")

for name, feats in [("all 16 features", all_feats), (f"keep set ({len(keep_feats)})", keep_feats)]:
    clf = HistGradientBoostingClassifier(random_state=0)
    clf.fit(tr[feats].astype(float), tr["source"])
    pred = clf.predict(va[feats].astype(float))
    print(f"== {name}")
    print(f"   accuracy {accuracy_score(va['source'], pred):.3f}   "
          f"balanced accuracy {balanced_accuracy_score(va['source'], pred):.3f}")
    labels = sorted(va["source"].unique())
    cm = pd.DataFrame(confusion_matrix(va["source"], pred, labels=labels),
                      index=[f"true {l}" for l in labels],
                      columns=[f"pred {l}" for l in labels])
    print(cm.to_string())
    print()
