"""Check whether large clusters are genuine near-copy groups or chains.

density = pairs present / pairs possible. A genuine campaign is near 1.0.
A chain is low. Also counts dropped rows that are not directly near-identical
to the row kept for their cluster.
"""
import csv
from collections import defaultdict

CL = "data/processed/near_duplicate_clusters.csv"
PAIRS = "data/processed/near_duplicate_pairs.csv"

with open(CL, newline="", encoding="utf-8") as f:
    cluster_rows = list(csv.DictReader(f))

members = defaultdict(list)
for r in cluster_rows:
    members[r["cluster"]].append(r)

edges = defaultdict(set)
with open(PAIRS, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        edges[r["row_a"]].add(r["row_b"])
        edges[r["row_b"]].add(r["row_a"])

stats = []
for root, items in members.items():
    ids = {r["row_id"] for r in items}
    n = len(ids)
    if n < 2:
        continue
    present = sum(len(edges[i] & ids) for i in ids) // 2
    possible = n * (n - 1) // 2
    stats.append((n, present, possible, present / possible))

stats.sort(reverse=True)
print("largest 15 clusters: size, pairs present, pairs possible, density")
for n, p, pos, d in stats[:15]:
    print(f"  {n:4} {p:7} {pos:7} {d:.2f}")
loose = [s for s in stats if s[0] >= 5 and s[3] < 0.5]
print(f"\nclusters with 5+ members and density under 0.5: {len(loose)} of {sum(1 for s in stats if s[0] >= 5)}")

indirect = total = 0
for root, items in members.items():
    keep = next(r["row_id"] for r in items if r["action"] == "keep")
    for r in items:
        if r["action"] == "drop":
            total += 1
            if keep not in edges[r["row_id"]]:
                indirect += 1
print(f"dropped rows: {total}; not directly near-identical to their kept copy: {indirect}")
