"""Step 4 (revised): global body de-duplication, then a time split per source.

Input : data/processed/messages_raw.csv
Output: data/processed/splits.csv                  one row per kept message
        data/processed/removed_body_duplicates.csv one row per removed copy
        data/processed/splits_manifest.json        SHA-256 of splits.csv, counts

Rules
  dedup  A body key is the SHA-256 of the normalized body (raw-message hash when
         the body is empty). Across all sources, one row per key is kept: the
         earliest by time. Keys carrying both labels stop the run. Afterwards no
         body key appears twice in train, val, or test combined (asserted).
  time   untroubled, apache: archive month (when the message was collected).
         spamassassin: Date header if its year is 2001-2005, else archive day.
         Sender-written Date headers are used only inside the corpus window.
  split  Per source, rows sorted by time: first 60% train, next 20% val,
         last 20% test. Rows are never moved after the cut.
"""
import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

MESSAGES = "data/processed/messages_raw.csv"
OUT = "data/processed/splits.csv"
REMOVED = "data/processed/removed_body_duplicates.csv"
MANIFEST = "data/processed/splits_manifest.json"
TRAIN, VAL = 0.60, 0.20
SA_YEARS = range(2001, 2006)
WARN_BELOW = 100
NO_TIME = datetime(1970, 1, 1, tzinfo=timezone.utc)
MONTH_BATCH = re.compile(r"(\d{4})-(\d{2})$")
DAY_BATCH = re.compile(r"(\d{4})(\d{2})(\d{2})_")
REMOVED_FIELDS = ["source", "label", "batch", "origin", "row_id",
                  "kept_row_id", "kept_origin", "key"]
SPLIT_FIELDS = ["row_id", "source", "batch", "label", "split",
                "time", "time_src", "key"]


def archive_time(batch):
    m = MONTH_BATCH.match(batch)
    if m:
        return datetime(int(m[1]), int(m[2]), 1, tzinfo=timezone.utc), "archive_month"
    m = DAY_BATCH.match(batch)
    if m:
        return datetime(int(m[1]), int(m[2]), int(m[3]), tzinfo=timezone.utc), "archive_day"
    return NO_TIME, "none"


EPOCH_NAME = re.compile(r"^(\d{9,10})\.")


def time_key(row):
    batch_time, batch_src = archive_time(row["batch"])
    if row["source"] == "untroubled":
        m = EPOCH_NAME.match(os.path.basename(row["origin"]))
        if m:
            dt = datetime.fromtimestamp(int(m[1]), tz=timezone.utc)
            if (dt.year, dt.month) == (batch_time.year, batch_time.month):
                return dt, "file_epoch"
        return batch_time, batch_src
    if row["date_ok"] == "1" and row["date_header"]:
        try:
            dt = parsedate_to_datetime(row["date_header"])
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            dt = dt.astimezone(timezone.utc)
            if row["source"] == "apache" or dt.year in SA_YEARS:
                return dt, "date_header"
        except Exception:
            pass
    return batch_time, batch_src


EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def body_key(row):
    # A body that is only whitespace normalizes to "", whose hash is EMPTY_SHA256.
    # Such messages have no body content, so key them on the full raw message.
    if int(row["body_chars"] or 0) > 0 and row["body_sha256"] != EMPTY_SHA256:
        return row["body_sha256"]
    return row["raw_sha256"]


def fmt(dt):
    return "none" if dt == NO_TIME else dt.strftime("%Y-%m-%d")


def main():
    with open(MESSAGES, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["row_id"] = int(r["row_id"])
        r["time"], r["time_src"] = time_key(r)
        r["key"] = body_key(r)
    rows.sort(key=lambda r: (r["time"], r["row_id"]))

    labels = defaultdict(set)
    for r in rows:
        labels[r["key"]].add(r["label"])
    mixed_keys = {k for k, v in labels.items() if len(v) > 1}
    ambiguous = [r for r in rows if r["key"] in mixed_keys]
    rows = [r for r in rows if r["key"] not in mixed_keys]
    print(f"label-conflict keys excluded: {len(mixed_keys)} ({len(ambiguous)} rows)")
    with open("data/processed/excluded_label_conflicts.csv", "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["row_id", "source", "label", "batch", "origin", "key"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(ambiguous)

    first, kept, removed = {}, [], []
    for r in rows:
        k = r["key"]
        if k in first:
            keeper = first[k]
            removed.append({
                "source": r["source"], "label": r["label"], "batch": r["batch"],
                "origin": r["origin"], "row_id": r["row_id"],
                "kept_row_id": keeper["row_id"], "kept_origin": keeper["origin"],
                "key": k,
            })
        else:
            first[k] = r
            kept.append(r)

    assert len({r["key"] for r in kept}) == len(kept), "body duplicate survived dedup"

    by_source = defaultdict(list)
    for r in kept:
        by_source[r["source"]].append(r)
    for items in by_source.values():
        items.sort(key=lambda r: (r["time"], r["row_id"]))
        n = len(items)
        n_train, n_val = int(n * TRAIN), int(n * VAL)
        for i, r in enumerate(items):
            if i < n_train:
                r["split"] = "train"
            elif i < n_train + n_val:
                r["split"] = "val"
            else:
                r["split"] = "test"

    print(f"body duplicates removed: {len(removed)} (earliest copy kept)")
    for key, n in sorted(Counter((r["source"], r["label"]) for r in removed).items()):
        print(f"   {key} -> {n}")
    print("assertion passed: no body key appears twice in the kept rows\n")

    warnings = []
    for source in sorted(by_source):
        items = by_source[source]
        print(f"== {source}: {len(items)} rows after dedup")
        print(f"   time from: {dict(Counter(r['time_src'] for r in items))}")
        labels_here = {r["label"] for r in items}
        for side in ("train", "val", "test"):
            part = [r for r in items if r["split"] == side]
            c = Counter(r["label"] for r in part)
            times = [r["time"] for r in part if r["time"] != NO_TIME]
            span = f"{fmt(min(times))} .. {fmt(max(times))}" if times else "no dates"
            print(f"   {side:5} n={len(part):5} {dict(c)}  {span}")
            for lab in sorted(labels_here):
                if c[lab] < WARN_BELOW:
                    warnings.append(f"{source} {side}: {c[lab]} {lab}")
        print()

    print("== overall")
    for side in ("train", "val", "test"):
        part = [r for r in kept if r["split"] == side]
        print(f"   {side:5} {dict(Counter(r['label'] for r in part))}")

    if warnings:
        print(f"\nWARNING: fewer than {WARN_BELOW} rows of a class in a split:")
        for w in warnings:
            print("   " + w)

    with open(REMOVED, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REMOVED_FIELDS)
        w.writeheader()
        w.writerows(removed)

    kept.sort(key=lambda r: r["row_id"])
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SPLIT_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in kept:
            w.writerow({**r, "time": "" if r["time"] == NO_TIME else r["time"].isoformat()})

    with open(OUT, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    counts = Counter(f"{r['split']}|{r['source']}|{r['label']}" for r in kept)
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump({
            "file": OUT,
            "sha256": digest,
            "rules": {"train": TRAIN, "val": VAL, "test": round(1 - TRAIN - VAL, 2),
                      "sa_date_years": [SA_YEARS.start, SA_YEARS.stop - 1]},
            "removed_body_duplicates": len(removed),
            "counts": dict(sorted(counts.items())),
        }, f, indent=2)
    print(f"\nwrote {OUT}")
    print(f"wrote {REMOVED} ({len(removed)} rows)")
    print(f"wrote {MANIFEST}  sha256={digest}")


if __name__ == "__main__":
    main()
