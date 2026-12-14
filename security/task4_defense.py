"""Task 4 - one defense: cap the link counts before the model sees them.

The attacks in Task 1 worked by adding links, because in training very link-heavy mail was almost
all legitimate. The defense clamps n_urls and n_url_hosts at the 95th percentile of legitimate
training mail (72 links, 7 hosts), values already stored in models/ham_reference.json. Above that
level, more links can no longer push a message toward "not flagged". The model file, threshold and
features.py stay frozen: the cap is applied to the feature values in front of the model.

The cap was checked on the validation split (caps from 5 to 72 links all block padding there with
no change in false alarms); the ham-reference value was kept because it was fixed in advance.
Evaluated on:
  1. cost: false alarms and spam recall on validation and test, with and without the cap
  2. the link-padding attack: all caught test spam with +100 links / +10 hosts
  3. the made-up emails from Task 1, padded with 100 links
  4. an adaptive attacker: ART HopSkipJump run again against the defended model
Output: security/results/defense.csv
"""
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from art.attacks.evasion import HopSkipJump  # noqa: E402
from art.estimators.classification import BlackBoxClassifier  # noqa: E402

from emails import BASE_SPAM, apply_all, render  # noqa: E402
from victim import (KEEP, OUT, ROOT, SEED, THRESHOLD, features_table,  # noqa: E402
                    score_email, score_features)

# The cap values come from a file A made before any of this testing (95th percentile of
# legitimate training mail), so they were not tuned to make the defense look good.
REF = json.load(open(ROOT / "models" / "ham_reference.json"))
CAP = {"n_urls": int(REF["n_urls"]["p95"]), "n_url_hosts": int(REF["n_url_hosts"]["p95"])}
IU, IH = KEEP.index("n_urls"), KEEP.index("n_url_hosts")  # column positions of the two features


def defended(x):
    """The defense: clamp the two link counts at the cap before the model sees them."""
    x = np.array(x, dtype=float, copy=True)
    x[:, IU] = np.minimum(x[:, IU], CAP["n_urls"])
    x[:, IH] = np.minimum(x[:, IH], CAP["n_url_hosts"])
    return x


def flags(x, defend):
    """True where the model flags the message as spam, with or without the defense."""
    return score_features(defended(x) if defend else x) >= THRESHOLD


f = features_table()
rows = []

# 1. Cost on clean mail: does the cap flag more legitimate mail, or catch less spam?
for split in ("val", "test"):
    d = f[f.split == split]
    x, y = d[KEEP].astype(float).values, d.y.values
    for defend in (False, True):
        fl = flags(x, defend)
        rows.append({"check": f"clean {split} mail", "defense": defend,
                     "ham_flagged": round(fl[y == 0].mean(), 4), "spam_recall": round(fl[y == 1].mean(), 4)})

# 2. Link padding on all caught test spam: the Task 1 attack, with and without the cap.
t = f[(f.split == "test") & (f.y == 1)]
xt = t[KEEP].astype(float).values
caught = xt[flags(xt, False)]  # only spam the undefended model catches can be "evaded"
pad = caught.copy()
pad[:, IU] += 100  # the attacker adds 100 links...
pad[:, IH] += 10   # ...spread over 10 ordinary sites
for defend in (False, True):
    rows.append({"check": f"link padding, {len(caught)} caught test spam", "defense": defend,
                 "evasion_rate": round((~flags(pad, defend)).mean(), 4)})  # share now not flagged

# 3. The made-up emails from Task 1, padded with 100 links, through the real feature code
for defend in (False, True):
    ev = []
    for e in BASE_SPAM:
        # Build the padded email, extract its features with the real code, then apply the cap.
        feats = score_email(render(apply_all(e, ["pad_links_100"])))["features"]
        ev.append(not flags(np.array([[feats[k] for k in KEEP]]), defend)[0])
    rows.append({"check": "link padding, 5 made-up emails", "defense": defend,
                 "evasion_rate": round(float(np.mean(ev)), 4)})

# 4. Adaptive attacker: HopSkipJump against the defended model. A real spammer who notices that
# padding stopped working would search for another route; this simulates that search.
# Same [0, 1] scaling as task1_feature_space.py.
train = f[f.split == "train"][KEEP].astype(float)
lo, hi = train.min().values, train.max().values
span = np.where(hi > lo, hi - lo, 1.0)
rng = np.random.default_rng(SEED)
sample = caught[rng.choice(len(caught), size=100, replace=False)]  # 100 messages keeps it ~1 min
# HopSkipJump needs a starting point on the "not flagged" side. Its own random search finds none
# once the cap is on, which would make the defense look perfect for the wrong reason. So both runs
# start from the nearest real legitimate training message that neither model flags.
ham = f[(f.split == "train") & (f.y == 0)][KEEP].astype(float).values
ham = ham[~flags(ham, False) & ~flags(ham, True)]
hu, su = (ham - lo) / span, (sample - lo) / span
# For each spam message, pick the closest such legitimate message (squared distance, scaled).
init = ham[np.argmin(((su[:, None, :] - hu[None, :, :]) ** 2).sum(-1), axis=1)]
for defend in (False, True):
    # The attacker sees only the verdict of the model it faces (undefended or capped).
    def predict_unit(u, defend=defend):
        s = flags(np.asarray(u, dtype=float) * span + lo, defend)
        return np.stack([~s, s], axis=1).astype(np.float32)
    clf = BlackBoxClassifier(predict_unit, input_shape=(len(KEEP),), nb_classes=2, clip_values=(0.0, 1.0))
    adv = HopSkipJump(clf, targeted=False, norm=2, max_iter=20, max_eval=1000, init_eval=100,
                      verbose=False).generate(x=su.astype(np.float32),
                                              x_adv_init=((init - lo) / span).astype(np.float32)) * span + lo
    evaded = ~flags(adv, defend)
    # Median change per feature among evading messages: shows which route the attacker took.
    d = adv - sample
    moved = {k: round(float(np.median(d[evaded, j])), 3) if evaded.any() else 0.0
             for j, k in enumerate(KEEP)}
    l2 = np.linalg.norm((adv - sample) / span, axis=1)  # how big a change was needed
    rows.append({"check": "adaptive HopSkipJump, 100 caught test spam", "defense": defend,
                 "evasion_rate": round(evaded.mean(), 4),
                 "median_l2_scaled": round(float(np.median(l2[evaded])), 4) if evaded.any() else None,
                 "median_feature_change": json.dumps(moved)})

df = pd.DataFrame(rows)
df.to_csv(OUT / "defense.csv", index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 400)
print(f"Cap: n_urls <= {CAP['n_urls']}, n_url_hosts <= {CAP['n_url_hosts']} (threshold {THRESHOLD})\n")
print(df.drop(columns=["median_feature_change"]).to_string(index=False))
print("\nAdaptive attack, median feature change of evading messages:")
for _, r in df[df.check.str.startswith("adaptive")].iterrows():
    print(f"  defense={r.defense}: {r.median_feature_change}")
