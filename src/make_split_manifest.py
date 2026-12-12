"""Writes results/split_manifest.csv: where each kept message came from, with its hash.
No message content: no subject, sender, addresses, or body. Anyone can re-download the
public archives and check each message against raw_sha256.
"""
import csv
import os

SPLITS = "data/processed/splits_final.csv"
MESSAGES = "data/processed/messages_raw.csv"
OUT = "results/split_manifest.csv"
FIELDS = ["row_id", "split", "source", "label", "batch", "origin", "msg_key", "raw_sha256", "time"]

with open(SPLITS, newline="", encoding="utf-8") as f:
    kept = {r["row_id"]: r for r in csv.DictReader(f)}
with open(MESSAGES, newline="", encoding="utf-8") as f:
    meta = {r["row_id"]: r for r in csv.DictReader(f) if r["row_id"] in kept}

os.makedirs("results", exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    for rid in sorted(kept, key=int):
        s, m = kept[rid], meta[rid]
        w.writerow({"row_id": rid, "split": s["split"], "source": s["source"],
                    "label": s["label"], "batch": s["batch"], "origin": m["origin"],
                    "msg_key": m["msg_key"], "raw_sha256": m["raw_sha256"], "time": s["time"]})
print(f"wrote {OUT} with {len(kept)} rows")
