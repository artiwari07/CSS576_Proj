import collections
import csv
import re

EMAIL = re.compile(r"[\w.+-]+@[\w.-]+")
MASK = lambda s: EMAIL.sub("<addr>", s or "").replace("\n", " | ")

rows = list(csv.DictReader(open("data/processed/messages_raw.csv", encoding="utf-8")))


def key(r):
    return r["body_sha256"] if int(r["body_chars"] or 0) > 0 else r["raw_sha256"]


groups = collections.defaultdict(list)
for r in rows:
    groups[key(r)].append(r)

mixed = {k: v for k, v in groups.items() if len({r["label"] for r in v}) > 1}
print(f"mixed-label keys: {len(mixed)}")

for k, v in mixed.items():
    print(f"\nkey {k[:12]}  copies={len(v)}  body_chars={v[0]['body_chars']}")
    print("  (label, source, batch) counts:",
          dict(collections.Counter((r["label"], r["source"], r["batch"]) for r in v)))
    for r in v[:5]:
        print(f"  {r['label']:4} {r['source']:12} {r['origin'][-40:]}  subj: {MASK(r['subject'])[:80]}")
    print("  body preview:", MASK(v[0]["body_text"])[:300])
