"""Part 4 analysis on TRAIN ONLY: variance, mutual information with the label,
correlation between features, PCA variance, and per-source means.

Validation and test rows are never loaded into any statistic here.
The per-source table is the key output: it shows whether a feature separates
spam from ham, or separates the sources (era and collection path).

Reads  data/processed/features.csv
Writes data/processed/feature_analysis.csv
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

SRC = "data/processed/features.csv"
OUT = "data/processed/feature_analysis.csv"
NON_FEATURE = {"row_id", "split", "label", "source", "parse_ok"}

df = pd.read_csv(SRC)
feats = [c for c in df.columns if c not in NON_FEATURE]
train = df[df["split"] == "train"].reset_index(drop=True)
X = train[feats].astype(float)
y = (train["label"] == "spam").astype(int)

print(f"train rows: {len(X)}   spam: {int(y.sum())}   ham: {int((1 - y).sum())}\n")

mi = mutual_info_classif(X, y, discrete_features=False, random_state=0)
stats = pd.DataFrame({
    "mean": X.mean(),
    "variance": X.var(),
    "frac_zero": (X == 0).mean(),
    "mutual_info": mi,
}).sort_values("mutual_info", ascending=False)
print("== per-feature statistics (train), sorted by mutual information")
print(stats.round(4).to_string())
print("\nNote: variance depends on each feature's scale. Compare mutual information, not variance, across features.\n")

corr = X.corr()
print("== feature pairs with |correlation| >= 0.8")
found = False
for i, a in enumerate(feats):
    for b in feats[i + 1:]:
        if abs(corr.loc[a, b]) >= 0.8:
            found = True
            print(f"   {a} ~ {b}: r = {corr.loc[a, b]:.3f}")
if not found:
    print("   none")

Z = StandardScaler().fit_transform(X)
pca = PCA().fit(Z)
cum = np.cumsum(pca.explained_variance_ratio_)
print("\n== PCA on standardized train features: cumulative variance explained")
for k in (1, 2, 3, 5, 8):
    if k <= len(cum):
        print(f"   top {k:2d} components: {cum[k - 1]:.1%}")

grouped = pd.concat([X, train[["source", "label"]]], axis=1) \
    .groupby(["source", "label"])[feats].mean().T
print("\n== per-source, per-label means (train)")
print(grouped.round(3).to_string())

stats.round(6).to_csv(OUT)
print(f"\nwrote {OUT}")
