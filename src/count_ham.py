import glob
import mailbox

for path in sorted(glob.glob("data/raw/ham/*.mbox")):
    box = mailbox.mbox(path)
    ok, bad = 0, 0
    for key in box.keys():
        try:
            box.get_message(key)
            ok += 1
        except Exception:
            bad += 1
    box.close()
    print(f"{path}  readable={ok}  unreadable={bad}")
