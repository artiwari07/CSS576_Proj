"""Cross-source check using the frozen configuration. VALIDATION only; test is not touched.
Same three designs as cross_source.py, so the result is comparable to the control.
Run from the project root.
"""
import json

from train_model import KEEP, fit, load, metrics

with open("data/processed/frozen_config.json", encoding="utf-8") as f:
    cfg = json.load(f)["config"]
df = load()


def part(split, sources=None):
    d = df[df["split"] == split]
    return d if sources is None else d[d["source"].isin(sources)]


designs = [
    ("within_sa", part("train", ["spamassassin"]), part("val", ["spamassassin"])),
    ("to_sa", part("train", ["untroubled", "apache"]), part("val", ["spamassassin"])),
    ("to_others", part("train", ["spamassassin"]), part("val", ["untroubled", "apache"])),
]
for name, tr, te in designs:
    clf = fit(tr, cfg)
    m = metrics(te["label"].to_numpy(), clf.predict(te[KEEP].astype(float)))
    print(f"{name:12} train {len(tr):6}  val {len(te):5}  acc {m['acc']:.3f}  "
          f"bal {m['bal_acc']:.3f}  spam P {m['spam_precision']:.3f} "
          f"R {m['spam_recall']:.3f} F1 {m['spam_f1']:.3f}")
