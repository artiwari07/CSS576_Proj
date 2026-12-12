import collections
import hashlib
import os

ROOT = "data/raw/spamassassin"
LABEL = {"spam": "spam", "spam_2": "spam",
         "easy_ham": "ham", "easy_ham_2": "ham", "hard_ham": "ham"}

by_hash = collections.defaultdict(list)
stray = []
unknown_folders = collections.Counter()

for dirpath, _, names in os.walk(ROOT):
    if dirpath == ROOT:
        continue
    folder = os.path.basename(dirpath)
    for name in names:
        path = os.path.join(dirpath, name)
        if name.startswith("._") or name in (".DS_Store", "cmds"):
            stray.append(path)
            continue
        if folder not in LABEL:
            unknown_folders[folder] += 1
            continue
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        by_hash[digest].append((LABEL[folder], folder, path))

total = sum(len(v) for v in by_hash.values())
dupes = {h: v for h, v in by_hash.items() if len(v) > 1}
redundant = sum(len(v) - 1 for v in dupes.values())
mixed = [v for v in dupes.values() if len({lab for lab, _, _ in v}) > 1]

print(f"messages hashed:          {total}")
print(f"unique contents:          {len(by_hash)}")
print(f"redundant copies:         {redundant}")
print(f"hashes repeated:          {len(dupes)}")
print(f"hashes with mixed labels: {len(mixed)}")
print(f"stray files:              {len(stray)}")
for p in stray:
    print("   ", p)
print(f"unrecognized folders:     {dict(unknown_folders)}")
print("\nexample mixed-label group:")
for lab, folder, path in (mixed[0] if mixed else []):
    print("   ", lab, path)
