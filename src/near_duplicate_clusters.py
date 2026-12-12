"""Report-only: group near-duplicate pairs into clusters and count what a keep-one rule drops.

Rule under review: in each cluster keep the earliest member (by time, then row_id);
drop the rest. Clusters are connected components of the pair graph.

Reads  data/processed/near_duplicate_pairs.csv, data/processed/splits.csv
Writes data/processed/near_duplicate_clusters.csv (one row per clustered message)
Changes no split, no message file, and no hash.
"""
import csv
from collections import Counter, defaultdict

PAIRS = "data/processed/near_duplicate_pairs.csv"
SPLITS = "data/processed/splits.csv"
OUT = "data/processed/near_duplicate_clusters.csv"

with open(SPLITS, newline="", encoding="utf-8") as f:
    meta = {r["row_id"]: r for r in csv.DictReader(f)}

parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra


with open(PAIRS, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        union(r["row_a"], r["row_b"])

clusters = defaultdict(list)
for rid in list(parent):
    clusters[find(rid)].append(rid)


def earliest_first(rid):
    t = meta[rid]["time"]
    return (t == "", t, int(rid))  # rows with no time sort last


keep, drop = set(), set()
sizes = Counter()
spanning = 0
with open(OUT, "w", newline="", encoding="utf-8") as out:
    w = csv.writer(out)
    w.writerow(["row_id", "split", "source", "label", "cluster", "cluster_size", "action"])
    for root, ids in clusters.items():
        ids.sort(key=earliest_first)
        sizes[len(ids)] += 1
        if len({meta[i]["split"] for i in ids}) > 1:
            spanning += 1
        keep.add(ids[0])
        drop.update(ids[1:])
        for i in ids:
            w.writerow([i, meta[i]["split"], meta[i]["source"], meta[i]["label"],
                        root, len(ids), "keep" if i in keep else "drop"])

print(f"clusters: {len(clusters)}; largest: {max(sizes)}; size distribution: {dict(sorted(sizes.items()))}")
print(f"clusters spanning more than one split: {spanning}")
print(f"rows to drop under keep-earliest: {len(drop)}\n")

dropped = Counter(meta[i]["split"] for i in drop)
print("dropped per split:", dict(dropped))
print()

kept_cells = Counter()
for rid, r in meta.items():
    if rid not in drop:
        kept_cells[(r["split"], r["source"], r["label"])] += 1
for split in ("train", "val", "test"):
    print(f"== {split} after keep-earliest")
    for (s, src, lab), n in sorted(kept_cells.items()):
        if s == split:
            print(f"   {src:14} {lab:5} {n}")
    labs = {lab for (s, _, lab) in kept_cells if s == split}
    if labs != {"spam", "ham"}:
        print(f"   WARNING: {split} has only {sorted(labs)}")
print(f"\nwrote {OUT}")
