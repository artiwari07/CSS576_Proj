"""Task 3 - membership inference with ART: can an attacker tell whether a message was in the
training set from the model's spam scores alone?

Part A - the real deployed model. Members = training messages, non-members = validation
         messages (the test set stays untouched), matched by (source, label) so both groups have
         the same mix. Caveat: validation mail is newer than training mail, so an attack can
         partly detect the time period rather than membership.
Part B - controlled comparison with no time gap. The training split is cut in half at random
         (within each source/label cell). Two models are trained on half 1 only:
           replica   - A's exact recipe (HistGradientBoosting, lr 0.03, 31 leaves, 100 rounds,
                       cell-balanced weights), i.e. the deployed model retrained on less data
           memorizer - deliberately over-trained (2,000 rounds, unlimited leaves, 1 sample per
                       leaf, no regularization)
         Members = half 1, non-members = half 2: same sources, same period.

Attacks (ART 1.20):
  rule-based - MembershipInferenceBlackBoxRuleBased: "member if the model classifies it right"
  black-box  - MembershipInferenceBlackBox with a random-forest attack model, trained on half
               of the members and non-members and scored on the other half
Equal numbers of members and non-members everywhere, so guessing scores 50%.
Output: security/results/second_attack.csv
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings("ignore")
from art.attacks.inference.membership_inference import (  # noqa: E402
    MembershipInferenceBlackBox, MembershipInferenceBlackBoxRuleBased)
from art.estimators.classification import BlackBoxClassifier  # noqa: E402

from victim import KEEP, MODEL, OUT, SEED, features_table  # noqa: E402

f = features_table()
# A "cell" is one source + label pair, e.g. "spamassassin|ham". Used for matching and weights.
f["cell"] = f.source + "|" + f.label
tr, va = f[f.split == "train"], f[f.split == "val"]


def cell_weights(d):
    """Same weighting as A's train_model.py: every (source, label) cell counts equally in total,
    so the huge untroubled spam archive does not drown out the small ham sources."""
    inv = 1.0 / d.cell.map(d.cell.value_counts())
    return (inv / inv.mean()).to_numpy()


def matched(a, b, cap=700):
    """Equal-size samples of a and b with the same count in every (source, label) cell."""
    pa, pb = [], []
    for c in sorted(set(a.cell) & set(b.cell)):
        n = min((a.cell == c).sum(), (b.cell == c).sum(), cap)
        pa.append(a[a.cell == c].sample(n=n, random_state=SEED))
        pb.append(b[b.cell == c].sample(n=n, random_state=SEED))
    return pd.concat(pa), pd.concat(pb)


def attack(model, members, nonmembers, train_all, nonmember_pool):
    """Run both ART attacks on one model and return their accuracies.

    members / nonmembers: equal-size groups the attacker must tell apart.
    train_all / nonmember_pool: the full groups, used only to report the model's own accuracy.
    """
    # The attacker sees the model's output probabilities for any message it submits.
    proba = lambda x: model.predict_proba(pd.DataFrame(x, columns=KEEP))  # noqa: E731
    est = BlackBoxClassifier(proba, input_shape=(len(KEEP),), nb_classes=2)
    # Model accuracy at the default 0.5 cut. A big train-vs-unseen gap is the usual sign of
    # memorization, which is what membership inference exploits.
    acc = lambda d: ((proba(d[KEEP].astype(float).values)[:, 1] >= 0.5) == d.y).mean()  # noqa: E731

    # Shuffle so the attack's train/eval halves both cover every cell.
    members = members.sample(frac=1, random_state=SEED)
    nonmembers = nonmembers.sample(frac=1, random_state=SEED)
    xm, ym = members[KEEP].astype(float).values, members.y.values
    xn, yn = nonmembers[KEEP].astype(float).values, nonmembers.y.values
    n = len(xm)
    h = n // 2

    # Attack 1 (rule-based): guess "member" whenever the model classifies the message correctly.
    rb = MembershipInferenceBlackBoxRuleBased(est)
    rb_acc = (rb.infer(xm, ym).sum() + (1 - rb.infer(xn, yn)).sum()) / (2 * n)

    # Attack 2 (learned): train a random forest on the model's outputs for half of each group,
    # then test it on the other half, which it has never seen. 50% = no better than guessing.
    bb = MembershipInferenceBlackBox(est, input_type="prediction", attack_model_type="rf")
    bb.fit(xm[:h], ym[:h], xn[:h], yn[:h])
    gm, gn = bb.infer(xm[h:], ym[h:]).ravel(), bb.infer(xn[h:], yn[h:]).ravel()
    return {"members": n, "nonmembers": n,
            "train_accuracy": round(acc(train_all), 4),
            "nonmember_accuracy": round(acc(nonmember_pool), 4),
            "rule_based_attack_accuracy": round(rb_acc, 4),
            "blackbox_attack_accuracy": round((gm.sum() + (1 - gn).sum()) / (2 * (n - h)), 4),
            "baseline": 0.5}


rows = []

# Part A: the deployed model, train vs validation
m, nm = matched(tr, va)
rows.append({"part": "A", "victim": "deployed model", "nonmembers_from": "validation (newer mail)",
             **attack(MODEL.clf, m, nm, tr, va)})

# Part B: replica and memorizer trained on half of train. Half 2 is from the same sources and
# period as half 1, so the only difference between members and non-members is training.
h1 = tr.groupby("cell", group_keys=False).apply(lambda d: d.sample(frac=0.5, random_state=SEED))
h2 = tr.drop(h1.index)
# replica: A's exact settings (see README "Model details"), trained on half the data.
replica = HistGradientBoostingClassifier(learning_rate=0.03, max_leaf_nodes=31, max_iter=100,
                                         early_stopping=False, random_state=0)
replica.fit(h1[KEEP].astype(float), h1.y, sample_weight=cell_weights(h1))
# memorizer: settings chosen to overfit on purpose: many rounds, unlimited tree size, leaves
# allowed to hold a single message, no regularization. It shows what a leaking model looks like.
memorizer = HistGradientBoostingClassifier(learning_rate=0.3, max_leaf_nodes=None, max_iter=2000,
                                           min_samples_leaf=1, l2_regularization=0.0,
                                           early_stopping=False, random_state=0)
memorizer.fit(h1[KEEP].astype(float), h1.y, sample_weight=cell_weights(h1))
m, nm = matched(h1, h2)
for name, model in [("replica of deployed recipe", replica), ("memorizer", memorizer)]:
    rows.append({"part": "B", "victim": name, "nonmembers_from": "other half of train (same period)",
                 **attack(model, m, nm, h1, h2)})

df = pd.DataFrame(rows)
df.to_csv(OUT / "second_attack.csv", index=False)
pd.set_option("display.width", 200)
print(df.drop(columns=["members", "nonmembers", "baseline"]).to_string(index=False))
print(f"\nMembers per group: A {rows[0]['members']}, B {rows[1]['members']} (guessing = 50%)")

# Why leakage is low: messages with identical feature values get identical scores, so the
# attacker cannot tell a training copy from an unseen one.
key = f[KEEP].round(6).astype(str).agg("|".join, axis=1)
print(f"{key.duplicated(keep=False).mean():.1%} of messages share their exact 10 feature values "
      f"with another message, so the model gives them identical scores.")
