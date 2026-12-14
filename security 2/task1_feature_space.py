"""Task 1b - feature-space evasion with ART (Adversarial Robustness Toolbox).

Why HopSkipJump and not FGSM: FGSM follows the model's gradient, and a gradient-boosted tree
ensemble has none. ART's tree-specific wrappers cover sklearn's GradientBoostingClassifier, not
HistGradientBoostingClassifier. HopSkipJump is a decision-based black-box attack: it needs only
the verdict, which is what a spammer who can test messages against a filter sees.

Target: 200 random test spam the model caught. Features scaled to [0, 1] by training min/max so
that no feature dominates the L2 distance. After the attack, counts are rounded to whole numbers
and clipped to valid values, then re-scored ("realizable").
Output: security/results/evasion_feature_space.csv
"""
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")  # ART and scikit-learn print harmless version warnings
from art.attacks.evasion import HopSkipJump  # noqa: E402
from art.estimators.classification import BlackBoxClassifier  # noqa: E402

from victim import KEEP, OUT, SEED, THRESHOLD, features_table, score_features  # noqa: E402

N_ATTACK = 200  # how many caught spam messages to attack
# Features that are whole-number counts or yes/no flags in a real email. The attack produces
# decimals, so these are rounded afterwards to check the result could exist as a real email.
INTEGER = ["has_html", "n_urls", "n_url_hosts", "subject_offer_terms", "url_ip_host",
           "subject_exclaims", "obfuscated_tokens"]

# Scale every feature to [0, 1] using the training min and max. Without this, n_urls (up to
# thousands) would dominate the distance and features like upper_ratio (0 to 1) would be ignored.
f = features_table()
train = f[f.split == "train"][KEEP].astype(float)
lo, hi = train.min().values, train.max().values
span = np.where(hi > lo, hi - lo, 1.0)  # avoid dividing by zero for a constant feature
to_unit = lambda x: (x - lo) / span  # noqa: E731
from_unit = lambda u: u * span + lo  # noqa: E731


def predict_unit(u):
    """What the attacker can observe: only the verdict at the real 0.11 threshold, as one-hot
    [not spam, spam]. HopSkipJump never sees scores or the model's inside."""
    spam = score_features(from_unit(np.asarray(u, dtype=float))) >= THRESHOLD
    return np.stack([~spam, spam], axis=1).astype(np.float32)


# Wrap the model so ART can query it like any classifier.
clf = BlackBoxClassifier(predict_unit, input_shape=(len(KEEP),), nb_classes=2, clip_values=(0.0, 1.0))

# Targets: spam from the test set that the model currently catches (a missed spam needs no attack).
test = f[(f.split == "test") & (f.y == 1)].copy()
test["score"] = score_features(test[KEEP])
caught = test[test.score >= THRESHOLD]
pick = caught.sample(n=min(N_ATTACK, len(caught)), random_state=SEED)
x0 = pick[KEEP].astype(float).values

# Untargeted: any change that flips "spam" to "not spam" counts. L2 = keep the total change small.
# max_iter / max_eval limit how many times the attacker may query the model.
attack = HopSkipJump(clf, targeted=False, norm=2, max_iter=20, max_eval=1000, init_eval=100, verbose=False)
x_adv = from_unit(attack.generate(x=to_unit(x0).astype(np.float32)))

# "Realizable" check: make the adversarial values possible for a real email (whole-number counts,
# nothing negative, never more link sites than links), then score again.
x_real = x_adv.copy()
for j, k in enumerate(KEEP):
    if k in INTEGER:
        x_real[:, j] = np.round(x_real[:, j])
    x_real[:, j] = np.clip(x_real[:, j], 0, None)
iu, ih = KEEP.index("n_urls"), KEEP.index("n_url_hosts")
x_real[:, ih] = np.minimum(x_real[:, ih], x_real[:, iu])

# One row per attacked message: scores before/after, whether it got through, how far it moved,
# and the change in each feature (d_<feature>), which shows the route the attack took.
out = pd.DataFrame({"row_id": pick.row_id.values, "source": pick.source.values,
                    "score_before": score_features(x0).round(4),
                    "score_after": score_features(x_adv).round(4),
                    "score_after_realizable": score_features(x_real).round(4)})
out["evaded"] = out.score_after < THRESHOLD
out["evaded_realizable"] = out.score_after_realizable < THRESHOLD
out["l2_scaled"] = np.linalg.norm(to_unit(x_adv) - to_unit(x0), axis=1).round(4)
for j, k in enumerate(KEEP):
    out[f"d_{k}"] = (x_real[:, j] - x0[:, j]).round(3)
out.to_csv(OUT / "evasion_feature_space.csv", index=False)

# Summary printed for the report.
print(f"Attacked {len(out)} caught test spam (threshold {THRESHOLD}).")
print(f"Evaded: {out.evaded.mean():.1%}; after rounding to valid values: {out.evaded_realizable.mean():.1%}")
print(f"Median L2 change (scaled): {out.l2_scaled[out.evaded].median():.3f}")
ev = out[out.evaded_realizable]
print("\nHow the realizable adversarial messages changed (median over evaded):")
for k in KEEP:
    d = ev[f"d_{k}"]
    print(f"  {k:24s} changed in {(d != 0).mean():5.1%}, median change {d[d != 0].median() if (d != 0).any() else 0:+.3f}")
