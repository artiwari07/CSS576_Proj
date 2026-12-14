"""Read-only Gmail fetch over IMAP. Nothing is marked as read, moved, or deleted."""
import imaplib
import re
import ssl

HOST = "imap.gmail.com"
PORT = 993
TIMEOUT_SECONDS = 30
MAX_BYTES = 10 * 1024 * 1024  # larger messages are not downloaded
FOLDERS = {"Inbox": "INBOX", "Spam": '"[Gmail]/Spam"'}


class MailError(Exception):
    """An error with a message that is safe and useful to show to the user."""


def fetch_recent(address, app_password, folder="Inbox", count=20):
    """Return the newest messages first as (id, raw bytes). raw is None if the message is too large."""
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
        return [(i.decode(), _fetch_one(mailbox, i)) for i in reversed(ids)]
    except (imaplib.IMAP4.error, OSError):
        raise MailError("The connection to Gmail failed while reading mail. Try again.")
    finally:
        try:
            mailbox.logout()
        except Exception:
            pass


def _fetch_one(mailbox, msg_id):
    _, response = mailbox.fetch(msg_id, "(RFC822.SIZE)")
    size = re.search(rb"RFC822\.SIZE (\d+)", response[0])
    if size and int(size.group(1)) > MAX_BYTES:
        return None
    # BODY.PEEK leaves the message unread.
    _, response = mailbox.fetch(msg_id, "(BODY.PEEK[])")
    return next((part[1] for part in response if isinstance(part, tuple)), None)
