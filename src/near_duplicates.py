"""Near-duplicate check on kept rows (MinHash + LSH). Reports only; removes nothing.

Method: body text lowercased, letters only, 5-word shingles, 128-permutation
MinHash, LSH candidates at estimated Jaccard >= 0.8. Bodies with fewer than
5 words are not checked.

Reads  data/processed/splits.csv, data/processed/messages_raw.csv
Writes data/processed/near_duplicate_pairs.csv
"""
import csv
import re
from collections import Counter, defaultdict

from datasketch import MinHash, MinHashLSH

MESSAGES = "data/processed/messages_raw.csv"
SPLITS = "data/processed/splits.csv"
PAIRS = "data/processed/near_duplicate_pairs.csv"
THRESHOLD = 0.8
NUM_PERM = 128
SHINGLE = 5
TOKEN = re.compile(r"[a-z]+")


def shingles(text):
    words = TOKEN.findall(text.lower())
    if len(words) < SHINGLE:
        return None
    return {" ".join(words[i:i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}


with open(SPLITS, newline="", encoding="utf-8") as f:
    meta = {r["row_id"]: r for r in csv.DictReader(f)}

with open(MESSAGES, newline="", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["row_id"] in meta]

lsh = MinHashLSH(threshold=THRESHOLD, num_perm=NUM_PERM)
sigs = {}
too_short = 0
for r in rows:
    sh = shingles(r["body_text"] or "")
    if sh is None:
        too_short += 1
        continue
    m = MinHash(num_perm=NUM_PERM)
    for s in sh:
        m.update(s.encode("utf-8", "replace"))
    sigs[r["row_id"]] = m
    lsh.insert(r["row_id"], m)

pairs = set()
for rid, m in sigs.items():
    for other in lsh.query(m):
        if other != rid:
            pairs.add(tuple(sorted((rid, other))))

adj = defaultdict(set)
for a, b in pairs:
    adj[a].add(b)
    adj[b].add(a)

split_of = {rid: meta[rid]["split"] for rid in sigs}
label_of = {rid: meta[rid]["label"] for rid in sigs}
source_of = {rid: meta[rid]["source"] for rid in sigs}

print(f"checked rows: {len(sigs)}; skipped (under {SHINGLE} words): {too_short}")
print(f"near-duplicate pairs at Jaccard >= {THRESHOLD}: {len(pairs)}")
print(f"rows with at least one near-copy: {len(adj)}\n")

within = Counter(split_of[a] for a, b in pairs if split_of[a] == split_of[b])
across = Counter(tuple(sorted((split_of[a], split_of[b])))
                 for a, b in pairs if split_of[a] != split_of[b])
conflict = sum(1 for a, b in pairs if label_of[a] != label_of[b])
print("pairs within the same split:", dict(within))
print("pairs across splits:", {f"{k[0]}-{k[1]}": v for k, v in across.items()})
print(f"pairs whose labels disagree: {conflict}\n")

for side in ("train", "val", "test"):
    members = [rid for rid in sigs if split_of[rid] == side]
    flagged = [rid for rid in members
               if any(split_of[n] != side for n in adj[rid])]
    print(f"{side:5} rows={len(members):6}  with near-copy in another split={len(flagged)}")
    by_cell = Counter((source_of[rid], label_of[rid]) for rid in flagged)
    totals = Counter((source_of[rid], label_of[rid]) for rid in members)
    for cell in sorted(totals):
        print(f"      {cell}: {by_cell.get(cell, 0)} of {totals[cell]}")

with open(PAIRS, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["row_a", "split_a", "source_a", "label_a",
                "row_b", "split_b", "source_b", "label_b", "est_jaccard"])
    for a, b in sorted(pairs):
        w.writerow([a, split_of[a], source_of[a], label_of[a],
                    b, split_of[b], source_of[b], label_of[b],
                    round(sigs[a].jaccard(sigs[b]), 3)])
print(f"\nwrote {PAIRS} ({len(pairs)} pairs)")
