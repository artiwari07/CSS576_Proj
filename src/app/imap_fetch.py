"""Read-only Gmail fetch over IMAP. Nothing is marked as read, moved, or deleted."""
import imaplib
import re
import ssl

HOST = "imap.gmail.com"
PORT = 993
TIMEOUT_SECONDS = 30
MAX_BYTES = 10 * 1024 * 1024  # larger messages are not downloaded
BATCH_MESSAGES = 25  # messages per request ...
BATCH_BYTES = 30 * 1024 * 1024  # ... or this much data, whichever comes first
FOLDERS = {"Inbox": "INBOX", "Spam": '"[Gmail]/Spam"'}


class MailError(Exception):
    """An error with a message that is safe and useful to show to the user."""


def fetch_recent(address, app_password, folder="Inbox", count=20, progress=None):
    """Return the newest messages first as (id, raw bytes). raw is None if the message is too large.

    progress, if given, is called as progress(done, total) while messages are downloaded."""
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
        status, _ = mailbox.select(FOLDERS[folder], readonly=True)
        if status != "OK":
            raise MailError(f"Could not open the {folder} folder.")
        _, data = mailbox.search(None, "ALL")
        ids = data[0].split()[-count:]
        found = _fetch_many(mailbox, ids, progress)
        return [(i.decode(), found[i]) for i in reversed(ids)]
    except (imaplib.IMAP4.error, OSError):
        raise MailError("The connection to Gmail failed while reading mail. Try again.")
    finally:
        try:
            mailbox.logout()
        except Exception:
            pass


def _fetch_many(mailbox, ids, progress):
    """Download in a few large requests instead of two per message: asking Gmail is the slow part."""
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
