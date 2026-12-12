"""Step 3: parse every message from all sources into one table.

Sources
  untroubled    data/raw/spam/extracted/<month>/...   label: spam
  spamassassin  data/raw/spamassassin/<archive>/...   label: from folder name
  apache        data/raw/ham/*.mbox                   label: ham

Outputs
  data/processed/messages_raw.csv        one row per kept message
  data/processed/removed_duplicates.csv  one row per exact duplicate removed

Dedup rule: exact duplicate raw bytes (SHA-256 of the full message).
The first copy in sorted order is kept. Body-level duplicates are counted
but not removed; they must share a group_id at split time.

Malformed input is kept, not dropped:
  parse_ok=0     the message could not be parsed
  date_ok=0      a Date header is present but is not a valid date
  header_fallbacks  headers that the email library could not parse
                    structurally; the raw text is used instead
"""
import csv
import glob
import hashlib
import itertools
import mailbox
import os
from collections import Counter, defaultdict
from email import message_from_bytes, policy
from email.utils import parseaddr, parsedate_to_datetime

UNTROUBLED_ROOT = "data/raw/spam/extracted"
SPAMASSASSIN_ROOT = "data/raw/spamassassin"
APACHE_GLOB = "data/raw/ham/*.mbox"
OUT_DIR = "data/processed"
OUT_MESSAGES = os.path.join(OUT_DIR, "messages_raw.csv")
OUT_REMOVED = os.path.join(OUT_DIR, "removed_duplicates.csv")
BODY_LIMIT = 20_000

SA_LABEL = {"spam": "spam", "spam_2": "spam",
            "easy_ham": "ham", "easy_ham_2": "ham", "hard_ham": "ham"}
STRAY_NAMES = {".DS_Store", "cmds"}

FIELDS = [
    "row_id", "label", "source", "batch", "origin", "msg_key",
    "raw_sha256", "raw_bytes", "body_sha256", "parse_ok", "parse_error",
    "n_defects", "from_addr", "from_domain", "to_header", "subject",
    "date_header", "date_ok", "received_count", "has_dkim", "has_list_id",
    "has_list_unsubscribe", "is_multipart", "n_attachments", "body_chars",
    "body_text",
]
REMOVED_FIELDS = ["label", "source", "batch", "origin", "msg_key",
                  "raw_sha256", "kept_origin", "kept_msg_key"]

skipped = Counter()
header_fallbacks = Counter()


def is_stray(name):
    return name.startswith("._") or name in STRAY_NAMES


def header(msg, name):
    """Structured value if the email library can parse it, else the raw text."""
    try:
        value = msg.get(name)
    except Exception:
        header_fallbacks[name] += 1
        value = next((v for k, v in msg.raw_items()
                      if k.lower() == name.lower()), None)
    return str(value).strip() if value is not None else ""


def body_text(msg):
    try:
        part = msg.get_body(preferencelist=("plain", "html"))
        return part.get_content() if part is not None else ""
    except Exception:
        return ""


def new_row(label, source, batch, origin, key):
    row = {field: "" for field in FIELDS}
    row.update(label=label, source=source, batch=batch,
               origin=origin, msg_key=str(key))
    return row


def fill_fields(msg, row):
    _, addr = parseaddr(header(msg, "From"))
    row["from_addr"] = addr.lower()
    row["from_domain"] = addr.rsplit("@", 1)[-1].lower() if "@" in addr else ""
    row["to_header"] = header(msg, "To")
    row["subject"] = header(msg, "Subject")

    row["date_header"] = header(msg, "Date")
    if row["date_header"]:
        try:
            parsedate_to_datetime(row["date_header"])
            row["date_ok"] = 1
        except Exception:
            row["date_ok"] = 0

    row["received_count"] = len(msg.get_all("Received", []))
    row["has_dkim"] = int(msg.get("DKIM-Signature") is not None)
    row["has_list_id"] = int(msg.get("List-Id") is not None)
    row["has_list_unsubscribe"] = int(msg.get("List-Unsubscribe") is not None)
    row["is_multipart"] = int(msg.is_multipart())

    n_att = 0
    for part in msg.walk():
        if part.is_multipart():
            continue
        if part.get_filename() or part.get_content_disposition() == "attachment":
            n_att += 1
    row["n_attachments"] = n_att

    text = body_text(msg)
    row["body_chars"] = len(text)
    normalized = " ".join(text.lower().split())
    row["body_sha256"] = hashlib.sha256(normalized.encode("utf-8", "replace")).hexdigest()
    row["body_text"] = text[:BODY_LIMIT]


def parse_message(raw, row):
    row["raw_sha256"] = hashlib.sha256(raw).hexdigest()
    row["raw_bytes"] = len(raw)
    try:
        msg = message_from_bytes(raw, policy=policy.default)
    except Exception as exc:
        row["parse_ok"] = 0
        row["parse_error"] = type(exc).__name__
        return row

    row["n_defects"] = len(msg.defects)
    try:
        fill_fields(msg, row)
        row["parse_ok"] = 1
    except Exception as exc:
        # Keep the row so it can be counted and examined; do not drop it.
        row["parse_ok"] = 0
        row["parse_error"] = type(exc).__name__
    return row


def untroubled_rows():
    for month in sorted(os.listdir(UNTROUBLED_ROOT)):
        month_dir = os.path.join(UNTROUBLED_ROOT, month)
        if not os.path.isdir(month_dir):
            continue
        for dirpath, _, files in os.walk(month_dir):
            for name in sorted(files):
                path = os.path.join(dirpath, name)
                if is_stray(name):
                    skipped["untroubled stray"] += 1
                    continue
                with open(path, "rb") as f:
                    raw = f.read()
                rel = os.path.relpath(path, UNTROUBLED_ROOT)
                yield parse_message(raw, new_row("spam", "untroubled", month, rel, name))


def spamassassin_rows():
    for dirpath, _, files in os.walk(SPAMASSASSIN_ROOT):
        if dirpath == SPAMASSASSIN_ROOT:
            skipped["spamassassin root files (archives, hashes)"] += len(files)
            continue
        folder = os.path.basename(dirpath)
        for name in sorted(files):
            path = os.path.join(dirpath, name)
            if is_stray(name):
                skipped["spamassassin stray"] += 1
                continue
            if folder not in SA_LABEL:
                raise SystemExit(f"unknown class folder: {path}")
            with open(path, "rb") as f:
                raw = f.read()
            rel = os.path.relpath(path, SPAMASSASSIN_ROOT)
            batch = rel.split(os.sep)[0]
            yield parse_message(raw, new_row(SA_LABEL[folder], "spamassassin",
                                             batch, rel, name))


def apache_rows():
    for path in sorted(glob.glob(APACHE_GLOB)):
        batch = os.path.basename(path).replace("apache-community-", "").replace(".mbox", "")
        box = mailbox.mbox(path)
        try:
            for key in box.keys():
                f = box.get_file(key)
                raw = f.read()
                f.close()
                yield parse_message(raw, new_row("ham", "apache", batch, path, key))
        finally:
            box.close()


def dedupe(rows):
    labels = defaultdict(set)
    for r in rows:
        labels[r["raw_sha256"]].add(r["label"])
    mixed = [h for h, l in labels.items() if len(l) > 1]
    if mixed:
        raise SystemExit(f"{len(mixed)} duplicate groups have conflicting labels; resolve first")

    first, kept, removed = {}, [], []
    for r in rows:
        h = r["raw_sha256"]
        if h in first:
            k = first[h]
            removed.append({
                "label": r["label"], "source": r["source"], "batch": r["batch"],
                "origin": r["origin"], "msg_key": r["msg_key"], "raw_sha256": h,
                "kept_origin": k["origin"], "kept_msg_key": k["msg_key"],
            })
        else:
            first[h] = r
            kept.append(r)
    return kept, removed


def clean_value(value):
    if isinstance(value, str):
        return value.replace("\x00", "")
    return value


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: clean_value(v) for k, v in row.items()})


def summarize(all_rows, kept, removed):
    groups = defaultdict(Counter)
    bodies = defaultdict(set)

    for r in all_rows:
        groups[(r["label"], r["source"])]["parsed"] += 1
    for r in removed:
        groups[(r["label"], r["source"])]["removed_duplicate"] += 1
    for r in kept:
        key = (r["label"], r["source"])
        g = groups[key]
        g["kept"] += 1
        if r["body_sha256"]:
            bodies[key].add(r["body_sha256"])
        g["parse_failed"] += r["parse_ok"] == 0
        g["bad_date"] += r["date_ok"] == 0
        if r["parse_ok"] == 1:
            g["has_defects"] += r["n_defects"] > 0
            g["no_subject"] += r["subject"] == ""
            g["no_date_header"] += r["date_header"] == ""
            g["has_attachment"] += r["n_attachments"] > 0
            g["no_body"] += r["body_chars"] == 0
            g["has_dkim"] += r["has_dkim"] == 1
            g["has_list_id"] += r["has_list_id"] == 1

    print(f"wrote {len(kept)} kept rows to {OUT_MESSAGES}")
    print(f"wrote {len(removed)} removed rows to {OUT_REMOVED}")
    print(f"skipped files: {dict(skipped)}")
    print(f"header fallbacks (unparseable header, raw text used): {dict(header_fallbacks)}\n")

    keys = ["parse_failed", "bad_date", "has_defects", "no_subject", "no_date_header",
            "has_attachment", "no_body", "has_dkim", "has_list_id"]
    for key in sorted(groups):
        g = groups[key]
        label, source = key
        print(f"{label:5} {source:14} parsed={g['parsed']} "
              f"removed_duplicate={g['removed_duplicate']} kept={g['kept']} "
              f"distinct_bodies={len(bodies[key])}")
        for k in keys:
            print(f"    {k:15} {g[k]}")
        print()

    labels_per_source = defaultdict(set)
    for label, source in groups:
        labels_per_source[source].add(label)
    for source, labs in sorted(labels_per_source.items()):
        status = "both classes" if len(labs) == 2 else f"ONE CLASS ONLY: {sorted(labs)}"
        print(f"{source}: {status}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_rows = list(itertools.chain(untroubled_rows(), spamassassin_rows(), apache_rows()))
    kept, removed = dedupe(all_rows)
    for i, r in enumerate(kept):
        r["row_id"] = i
    write_csv(OUT_MESSAGES, FIELDS, kept)
    write_csv(OUT_REMOVED, REMOVED_FIELDS, removed)
    summarize(all_rows, kept, removed)


if __name__ == "__main__":
    main()
