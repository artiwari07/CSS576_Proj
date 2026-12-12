"""Build features.csv for every row in splits_final.csv, reading raw bytes from disk.

Each message's bytes are hashed and compared with raw_sha256 from messages_raw.csv
before extraction. Any mismatch stops the run.

Reads  data/processed/splits_final.csv, data/processed/messages_raw.csv, raw files
Writes data/processed/features.csv            empty cell = missing
       data/processed/features_manifest.json  hashes of the code and output
"""
import csv
import hashlib
import json
import mailbox
import os
from collections import Counter

from features import FEATURES, extract

MESSAGES = "data/processed/messages_raw.csv"
SPLITS = "data/processed/splits_final.csv"
OUT = "data/processed/features.csv"
MANIFEST = "data/processed/features_manifest.json"
ROOT = {"untroubled": "data/raw/spam/extracted", "spamassassin": "data/raw/spamassassin"}
COLUMNS = ["row_id", "split", "label", "source", "parse_ok"] + FEATURES


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_raw(row, boxes):
    if row["source"] == "apache":
        path = row["origin"]
        if path not in boxes:
            boxes[path] = mailbox.mbox(path)
        return boxes[path].get_bytes(int(row["msg_key"]))
    with open(os.path.join(ROOT[row["source"]], row["origin"]), "rb") as f:
        return f.read()


def main():
    with open(SPLITS, newline="", encoding="utf-8") as f:
        frozen = {r["row_id"]: r for r in csv.DictReader(f)}
    with open(MESSAGES, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["row_id"] in frozen]
    rows.sort(key=lambda r: int(r["row_id"]))

    boxes, missing, counts = {}, Counter(), Counter()
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for m in rows:
            raw = load_raw(m, boxes)
            if hashlib.sha256(raw).hexdigest() != m["raw_sha256"]:
                raise SystemExit(f"row {m['row_id']}: bytes do not match raw_sha256; stopping")
            feats = extract(raw)
            s = frozen[m["row_id"]]
            for name in FEATURES:
                if feats[name] is None:
                    missing[(s["split"], name)] += 1
            counts[(s["split"], s["label"])] += 1
            w.writerow({"row_id": m["row_id"], "split": s["split"], "label": s["label"],
                        "source": s["source"], **feats})

    print(f"wrote {sum(counts.values())} rows to {OUT}\n")
    for key in sorted(counts):
        print(f"   {key}: {counts[key]}")
    if missing:
        print("\nmissing values by split and feature:")
        for key in sorted(missing):
            print(f"   {key}: {missing[key]}")
    else:
        print("\nno missing values")

    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump({
            "features_py_sha256": sha256_file("src/features.py"),
            "features_csv_sha256": sha256_file(OUT),
            "splits_sha256": sha256_file(SPLITS),
            "features": FEATURES,
        }, f, indent=2)
    print(f"\nwrote {MANIFEST}")


if __name__ == "__main__":
    main()
