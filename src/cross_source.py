"""Cross-source check on VALIDATION. Diagnostic; nothing is tuned. Test is not touched.

All models use the 10-feature keep set with balanced class weights.
  within_sa   train: SpamAssassin train        test: SpamAssassin validation
  to_sa       train: untroubled + apache train test: SpamAssassin validation
  to_others   train: SpamAssassin train        test: untroubled + apache validation

The gap between within_sa and to_sa shows how much the result depends on source.
"""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support

KEEP = ["body_offer_per_1k_words", "has_html", "html_tag_density", "upper_ratio",
        "n_urls", "n_url_hosts", "subject_offer_terms", "url_ip_host",
        "subject_exclaims", "obfuscated_tokens"]

df = pd.read_csv("data/processed/features.csv")


def part(split, sources=None):
    d = df[df["split"] == split]
    if sources is not None:
        d = d[d["source"].isin(sources)]
    return d


def run(name, train, test):
    clf = HistGradientBoostingClassifier(class_weight="balanced", random_state=0)
    clf.fit(train[KEEP].astype(float), train["label"])
    pred = clf.predict(test[KEEP].astype(float))
    y = test["label"].to_numpy()
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=["spam", "ham"], zero_division=0)
    print(f"== {name}")
    print(f"   train {len(train)} {train['label'].value_counts().to_dict()}  "
          f"test {len(test)} {test['label'].value_counts().to_dict()}")
    print(f"   acc {accuracy_score(y, pred):.3f}  bal_acc {balanced_accuracy_score(y, pred):.3f}  "
          f"spam P {p[0]:.3f} R {r[0]:.3f} F1 {f[0]:.3f}  ham P {p[1]:.3f} R {r[1]:.3f}")
    for src in sorted(test["source"].unique()):
        m = (test["source"] == src).to_numpy()
        print(f"   {src:14} n={m.sum():5}  correct {accuracy_score(y[m], pred[m]):.3f}")
    print()


run("within_sa",
    part("train", ["spamassassin"]), part("val", ["spamassassin"]))
run("to_sa (trained on untroubled + apache)",
    part("train", ["untroubled", "apache"]), part("val", ["spamassassin"]))
run("to_others (trained on spamassassin)",
    part("train", ["spamassassin"]), part("val", ["untroubled", "apache"]))
