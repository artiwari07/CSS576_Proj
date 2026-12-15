"""Read-only Gmail fetch over IMAP. Nothing is marked as read, moved, or deleted."""
import base64
import imaplib
import re
import ssl
from collections import namedtuple
from datetime import timedelta

HOST = "imap.gmail.com"
PORT = 993
TIMEOUT_SECONDS = 30
MAX_BYTES = 10 * 1024 * 1024  # larger messages are not downloaded
BATCH_MESSAGES = 25  # messages per request ...
BATCH_BYTES = 30 * 1024 * 1024  # ... or this much data, whichever comes first
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
# Gmail marks its built-in folders with these flags, whatever language the account uses.
SPECIAL_FOLDERS = {"\\all": "All Mail", "\\important": "Important", "\\flagged": "Starred",
                   "\\sent": "Sent", "\\drafts": "Drafts", "\\junk": "Spam", "\\trash": "Trash"}

# messages: newest first, as (id, raw bytes); total: how many messages matched; folders: (name shown, IMAP name)
Fetched = namedtuple("Fetched", "messages total folders")


class MailError(Exception):
    """An error with a message that is safe and useful to show to the user."""


def fetch_recent(address, app_password, folder="INBOX", count=20, unread_only=False, since=None,
                 until=None, progress=None):
    """Download the newest messages that match, as a Fetched tuple. A raw message is None if it is too large.

    folder is an IMAP folder name; since and until are dates (until is included); progress, if given,
    is called as progress(done, total) while messages are downloaded."""
    # Gmail shows app passwords in groups of four; the spaces are not part of the password.
    password = "".join(app_password.split())
    try:
        # imaplib does not verify certificates unless it is given a context that does.
        mailbox = imaplib.IMAP4_SSL(HOST, PORT, ssl_context=ssl.create_default_context(),
                                    timeout=TIMEOUT_SECONDS)
    except ssl.SSLCertVerificationError:
        raise MailError("Could not verify Gmail's certificate, so your password was not sent. "
                        "Check your network, or your Python certificate installation.")
    except OSError:
        raise MailError("Could not connect to Gmail. Check your internet connection.")

    try:
        try:
            mailbox.login(address.strip(), password)
        except (imaplib.IMAP4.error, UnicodeEncodeError):
            raise MailError("Gmail rejected the sign-in. Use your full address and a 16-character "
                            "app password, not your normal password.")
        folders = _folders(mailbox)
        status, _ = mailbox.select(_quote(folder), readonly=True)
        if status != "OK":
            raise MailError("Could not open that folder.")
        criteria = ["UNSEEN"] if unread_only else []
        if since:
            criteria += ["SINCE", _date(since)]
        if until:
            criteria += ["BEFORE", _date(until + timedelta(days=1))]  # BEFORE leaves out the day itself
        _, data = mailbox.search(None, *(criteria or ["ALL"]))
        matching = data[0].split()
        ids = matching[-count:]
        found = _fetch_many(mailbox, ids, progress)
        return Fetched([(i.decode(), found[i]) for i in reversed(ids)], len(matching), folders)
    except (imaplib.IMAP4.error, OSError):
        raise MailError("The connection to Gmail failed while reading mail. Try again.")
    finally:
        try:
            mailbox.logout()
        except Exception:
            pass


def _date(day):
    return f"{day.day:02d}-{MONTHS[day.month - 1]}-{day.year}"


def _quote(name):
    return '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _folders(mailbox):
    """Every folder and label that can be opened, as (name shown, IMAP name): Inbox, Gmail's own, then labels."""
    _, lines = mailbox.list()
    inbox, special, labels = [], [], []
    for line in lines:
        match = re.match(rb'\(([^)]*)\) (?:"[^"]*"|NIL) (.+)$', line) if isinstance(line, bytes) else None
        if not match:
            continue
        flags = {flag.lower() for flag in match.group(1).decode().split()}
        name = match.group(2).decode()
        if name.startswith('"') and name.endswith('"'):
            name = re.sub(r"\\(.)", r"\1", name[1:-1])
        if "\\noselect" in flags:
            continue
        shown = next((SPECIAL_FOLDERS[flag] for flag in flags if flag in SPECIAL_FOLDERS), None)
        if name.upper() == "INBOX":
            inbox.append(("Inbox", name))
        elif shown:
            special.append((shown, name))
        else:
            labels.append((_utf7(name), name))
    order = list(SPECIAL_FOLDERS.values())
    return inbox + sorted(special, key=lambda f: order.index(f[0])) + sorted(labels)


def _utf7(name):
    """IMAP writes non-ASCII folder names in a modified UTF-7; turn them back into text."""
    def decode(match):
        if not match.group(1):
            return "&"
        text = match.group(1).replace(",", "/")
        return base64.b64decode(text + "=" * (-len(text) % 4)).decode("utf-16-be")
    return re.sub(r"&([^-]*)-", decode, name)


def _fetch_many(mailbox, ids, progress):
    """Download in a few large requests instead of two per message: asking Gmail is the slow part."""
    if not ids:
        return {}
    sizes = _sizes(mailbox, ids)
    found = {i: None for i in ids}  # None stays for messages that are too large
    wanted = [i for i in ids if sizes.get(i, 0) <= MAX_BYTES]
    done = len(ids) - len(wanted)
    for batch in _batches(wanted, sizes):
        found.update(_bodies(mailbox, batch))
        done += len(batch)
        if progress:
            progress(done, len(ids))
    return found


def _sizes(mailbox, ids):
    _, response = mailbox.fetch(b",".join(ids).decode(), "(RFC822.SIZE)")
    sizes = {}
    for line in response:
        line = line[0] if isinstance(line, tuple) else line
        match = re.match(rb"\s*(\d+) \(.*RFC822\.SIZE (\d+)", line or b"")
        if match:
            sizes[match.group(1)] = int(match.group(2))
    return sizes


def _batches(ids, sizes):
    batch, total = [], 0
    for i in ids:
        if batch and (len(batch) >= BATCH_MESSAGES or total + sizes.get(i, 0) > BATCH_BYTES):
            yield batch
            batch, total = [], 0
        batch.append(i)
        total += sizes.get(i, 0)
    if batch:
        yield batch


def _bodies(mailbox, batch):
    # BODY.PEEK leaves the messages unread.
    _, response = mailbox.fetch(b",".join(batch).decode(), "(BODY.PEEK[])")
    found = {}
    for part in response:
        if isinstance(part, tuple):
            number = re.match(rb"\s*(\d+) ", part[0])
            if number:
                found[number.group(1)] = part[1]
    for i in batch:  # anything the batch did not return is asked for on its own
        if i not in found:
            _, response = mailbox.fetch(i.decode(), "(BODY.PEEK[])")
            found[i] = next((part[1] for part in response if isinstance(part, tuple)), None)
    return found
