"""Mutual information with the label, computed within SpamAssassin train only.
Holds source and era fixed, so it measures spam-vs-ham signal, not collection.
Reads data/processed/features.csv
"""
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

NON_FEATURE = {"row_id", "split", "label", "source", "parse_ok"}
df = pd.read_csv("data/processed/features.csv")
sa = df[(df["split"] == "train") & (df["source"] == "spamassassin")]
feats = [c for c in df.columns if c not in NON_FEATURE]
X = sa[feats].astype(float)
y = (sa["label"] == "spam").astype(int)
print(f"SpamAssassin train: {len(sa)} rows, spam {int(y.sum())}, ham {int((1 - y).sum())}\n")
mi = pd.Series(mutual_info_classif(X, y, discrete_features=False, random_state=0), index=feats)
print(mi.sort_values(ascending=False).round(4).to_string())
