"""Part 5 check: can the features predict which SOURCE a message came from?
Fit on train, report on validation. Diagnostic only; no tuning.
Reads data/processed/features.csv
"""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score
from sklearn.dummy import DummyClassifier

NON_FEATURE = {"row_id", "split", "label", "source", "parse_ok"}
df = pd.read_csv("data/processed/features.csv")
feats = [c for c in df.columns if c not in NON_FEATURE]
tr = df[df["split"] == "train"]
va = df[df["split"] == "val"]

clf = HistGradientBoostingClassifier(random_state=0)
clf.fit(tr[feats].astype(float), tr["source"])
pred = clf.predict(va[feats].astype(float))
chance = DummyClassifier(strategy="most_frequent").fit(tr[feats], tr["source"])
print(f"validation accuracy: {accuracy_score(va['source'], pred):.3f}")
print(f"majority-class baseline: {accuracy_score(va['source'], chance.predict(va[feats])):.3f}")
print(f"val source counts: {va['source'].value_counts().to_dict()}\n")

imp = permutation_importance(clf, va[feats].astype(float), va["source"],
                             n_repeats=5, random_state=0)
ranked = pd.Series(imp.importances_mean, index=feats).sort_values(ascending=False)
print("permutation importance for predicting source (validation):")
print(ranked.round(4).to_string())
