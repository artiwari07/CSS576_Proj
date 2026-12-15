"""Read uploaded mail files in memory: single emails (.eml) and mailboxes holding many (mbox)."""
import re
from datetime import timezone
from email.utils import parsedate_to_datetime

# In an mbox file, each message starts with a line beginning "From " (an .eml header says "From:").
SEPARATOR = re.compile(rb"^From [^\r\n]*\r?\n", re.M)
DATE = re.compile(rb"^Date:[ \t]*([^\r\n]+)", re.M | re.I)


def read_files(files, limit):
    """files: list of (name, bytes). Returns (the newest `limit` messages, number found).

    Messages are (name, raw) pairs, newest first by their Date header; the mbox "From " line is
    not part of a message. Only the messages returned are copied out of the files.
    """
    found = []  # (time, order, name, data, start, end)
    for name, data in files:
        if data.startswith(b"From "):
            lines = list(SEPARATOR.finditer(data))
            ends = [line.start() for line in lines[1:]] + [len(data)]
            spans = [(line.end(), end) for line, end in zip(lines, ends)]
        else:
            spans = [(0, len(data))]
        for start, end in spans:
            found.append((_time(data, start, end), len(found), name, data, start, end))
    found.sort(key=lambda m: (m[0], m[1]), reverse=True)
    return [(name, data[start:end]) for _, _, name, data, start, end in found[:limit]], len(found)


def _time(data, start, end):
    """Seconds since 1970 from the Date header, or 0 if there is none that can be read."""
    blank = data.find(b"\n\n", start, end)
    crlf = data.find(b"\r\n\r\n", start, end)
    header_end = min((i for i in (blank, crlf, end) if i >= 0))
    match = DATE.search(data[start:header_end])
    if not match:
        return 0.0
    try:
        when = parsedate_to_datetime(match.group(1).decode("ascii", "replace").strip())
        return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()
    except (TypeError, ValueError, OverflowError):
        return 0.0
