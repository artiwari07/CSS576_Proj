"""Untuned baselines, scored on VALIDATION only. Test is scored once, at the end,
together with the final model.

1. always_spam      predict spam for every message
2. source_majority  predict each source's majority label from train
                    (apache -> ham, untroubled -> spam, spamassassin -> ham)
3. one_feature      spam if body_offer_per_1k_words > t, t chosen on train to maximize spam F1

Each is reported overall and within SpamAssassin, the one source with both labels
from the same era.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, precision_recall_fscore_support)

df = pd.read_csv("data/processed/features.csv")
tr = df[df["split"] == "train"].reset_index(drop=True)
va = df[df["split"] == "val"].reset_index(drop=True)
y_va = (va["label"] == "spam").astype(int).to_numpy()
sa_mask = (va["source"] == "spamassassin").to_numpy()


def report(name, y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average=None,
                                                 labels=[1, 0], zero_division=0)
    print(f"{name:18} acc {accuracy_score(y, pred):.3f}  "
          f"bal_acc {balanced_accuracy_score(y, pred):.3f}  "
          f"spam P {p[0]:.3f} R {r[0]:.3f} F1 {f[0]:.3f}  ham R {r[1]:.3f}")


print(f"validation: {len(va)} rows, spam {y_va.sum()}, ham {(1 - y_va).sum()}\n")
print("== overall")
report("always_spam", y_va, np.ones(len(va), dtype=int))

majority = tr.groupby("source")["label"].agg(lambda s: s.value_counts().idxmax())
src_pred = (va["source"].map(majority) == "spam").astype(int).to_numpy()
print(f"   source majority map (from train): {majority.to_dict()}")
report("source_majority", y_va, src_pred)

x_tr = tr["body_offer_per_1k_words"].to_numpy()
y_tr = (tr["label"] == "spam").astype(int).to_numpy()
best_t, best_f1 = None, -1.0
for t in np.unique(np.quantile(x_tr, np.linspace(0, 1, 201))):
    f1 = f1_score(y_tr, (x_tr > t).astype(int), zero_division=0)
    if f1 > best_f1:
        best_t, best_f1 = t, f1
print(f"   one_feature threshold chosen on train: {best_t:.4f} (train spam F1 {best_f1:.3f})")
one_pred = (va["body_offer_per_1k_words"].to_numpy() > best_t).astype(int)
report("one_feature", y_va, one_pred)

print("\n== within SpamAssassin (validation)")
ysa, n_sa = y_va[sa_mask], int(sa_mask.sum())
print(f"   rows {n_sa}, spam {ysa.sum()}, ham {(1 - ysa).sum()}")
report("always_spam", ysa, np.ones(n_sa, dtype=int))
report("source_majority", ysa, src_pred[sa_mask])
report("one_feature", ysa, one_pred[sa_mask])
