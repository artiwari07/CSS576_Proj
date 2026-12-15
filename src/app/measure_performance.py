"""Speed and memory of the checking path, on made-up messages. Run from the project root:

    .venv/bin/python src/app/measure_performance.py

Download time from Gmail is not included; the app shows the total time after each check.
"""
import os
import resource
import statistics
import sys
import time
from email.mime.text import MIMEText
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "app"), str(ROOT / "src")]
os.chdir(ROOT)


def peak_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)


started = time.perf_counter()
from checker import check, explain  # noqa: E402
from features import extract  # noqa: E402
from model_api import load_model  # noqa: E402

model = load_model()
print(f"load libraries and model: {time.perf_counter() - started:.2f} s, peak memory {peak_mb():.0f} MB\n")


def message(kilobytes, html):
    """A made-up message of about this size: ordinary sentences, and a link every few lines."""
    sentence = "Here is an update about the project and the meeting we planned for next week. "
    link = "https://example.com/news/item "
    block = (f"<p>{sentence * 3}<a href='{link.strip()}'>read more</a></p>\n" if html
             else f"{sentence * 3}{link}\n")
    body = block * max(1, round(kilobytes * 1024 / len(block)))
    msg = MIMEText(f"<html><body>{body}</body></html>" if html else body, "html" if html else "plain")
    msg["From"], msg["Subject"] = "news@example.com", "Weekly update"
    return msg.as_bytes()


def milliseconds(function, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times)


print(f"{'message':<16}{'check (ms)':>12}{'of which features':>20}{'why flagged (ms)':>19}{'msgs/day, 1 core':>19}")
for name, kilobytes, html, repeats in [("2 KB text", 2, False, 200), ("20 KB HTML", 20, True, 100),
                                       ("100 KB HTML", 100, True, 30), ("1 MB HTML", 1024, True, 5),
                                       ("9 MB HTML", 9 * 1024, True, 3)]:
    raw = message(kilobytes, html)
    item = check(raw, model)
    total = milliseconds(lambda: check(raw, model), repeats)
    features = milliseconds(lambda: extract(raw), repeats)
    why = milliseconds(lambda: explain(item, model), repeats)
    print(f"{name:<16}{total:>12.1f}{features:>20.1f}{why:>19.1f}{86_400_000 / total:>19,.0f}")

batch = [message(20, True) for _ in range(200)]
started = time.perf_counter()
results = [check(raw, model) for raw in batch]
print(f"\n200 messages of 20 KB: {time.perf_counter() - started:.2f} s; "
      f"peak memory of this process, all runs above included: {peak_mb():.0f} MB")
