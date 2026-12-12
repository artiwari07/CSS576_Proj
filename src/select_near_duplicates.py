"""Remove near-duplicates so that no two kept rows are directly near-identical.

Rule (greedy independent set, earliest first): visit rows in time order and keep a
row unless it is a near-copy (estimated Jaccard >= 0.8, from near_duplicate_pairs.csv)
of a row already kept. Every removed row is then directly near-identical to the kept
row it is recorded against. Chains A-B-C where A and C are dissimilar may survive,
because neither is a near-copy of the other.

Reads  data/processed/splits.csv, data/processed/near_duplicate_pairs.csv
Writes data/processed/splits_final.csv              split used for all later steps
       data/processed/removed_near_duplicates.csv   one row per removed message
       data/processed/splits_final_manifest.json    sha256 and counts
Leaves splits.csv, messages_raw.csv, and the split assignments unchanged.
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone

SPLITS = "data/processed/splits.csv"
PAIRS = "data/processed/near_duplicate_pairs.csv"
OUT = "data/processed/splits_final.csv"
REMOVED = "data/processed/removed_near_duplicates.csv"
MANIFEST = "data/processed/splits_final_manifest.json"
NO_TIME = datetime.max.replace(tzinfo=timezone.utc)

with open(SPLITS, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    rows = list(reader)
meta = {r["row_id"]: r for r in rows}


def time_order(rid):
    t = meta[rid]["time"]
    return (datetime.fromisoformat(t) if t else NO_TIME, int(rid))


edges = defaultdict(set)
jacc = {}
with open(PAIRS, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        a, b = r["row_a"], r["row_b"]
        edges[a].add(b)
        edges[b].add(a)
        jacc[frozenset((a, b))] = float(r["est_jaccard"])

kept, dropped = set(), {}
for rid in sorted(edges, key=time_order):
    kept_nbrs = [n for n in edges[rid] if n in kept]
    if kept_nbrs:
        keeper = min(kept_nbrs, key=time_order)
        dropped[rid] = (keeper, jacc[frozenset((rid, keeper))])
    else:
        kept.add(rid)

inside = [(a, b) for a in kept for b in edges.get(a, ()) if b in kept]
assert not inside, f"{len(inside)} kept pairs are still near-copies"

print(f"rows in the near-duplicate graph: {len(edges)}")
print(f"removed: {len(dropped)}")
print("kept near-copy pairs: 0 (asserted)\n")

before = Counter((r["split"], r["source"], r["label"]) for r in rows)
removed_cells = Counter((meta[rid]["split"], meta[rid]["source"], meta[rid]["label"])
                        for rid in dropped)
final = [r for r in rows if r["row_id"] not in dropped]
after = Counter((r["split"], r["source"], r["label"]) for r in final)

for split in ("train", "val", "test"):
    print(f"== {split}")
    cells = sorted(c for c in before if c[0] == split)
    for c in cells:
        print(f"   {c[1]:14} {c[2]:5} before={before[c]:6} removed={removed_cells[c]:5} "
              f"after={after[c]:6}")
    labels_after = {c[2] for c in after if c[0] == split}
    if labels_after != {"spam", "ham"}:
        print(f"   WARNING: {split} has only {sorted(labels_after)}")
    print()

with open(REMOVED, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["row_id", "split", "source", "label", "time",
                "kept_row_id", "kept_split", "est_jaccard", "reason"])
    for rid in sorted(dropped, key=time_order):
        keeper, j = dropped[rid]
        m = meta[rid]
        w.writerow([rid, m["split"], m["source"], m["label"], m["time"],
                    keeper, meta[keeper]["split"], round(j, 3),
                    "near-copy of a kept row (est. Jaccard >= 0.8)"])

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(final)

with open(OUT, "rb") as f:
    digest = hashlib.sha256(f.read()).hexdigest()
counts = Counter(f"{r['split']}|{r['source']}|{r['label']}" for r in final)
with open(MANIFEST, "w", encoding="utf-8") as f:
    json.dump({
        "file": OUT,
        "sha256": digest,
        "source_split": SPLITS,
        "rule": "greedy independent set over the near-copy graph (est. Jaccard >= 0.8), earliest first",
        "removed": len(dropped),
        "counts": dict(sorted(counts.items())),
    }, f, indent=2)

print(f"wrote {OUT}")
print(f"wrote {REMOVED} ({len(dropped)} rows)")
print(f"wrote {MANIFEST}  sha256={digest}")
