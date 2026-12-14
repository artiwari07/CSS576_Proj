"""Run from the project root: .venv/bin/python -m unittest discover src/app/tests"""
import imaplib
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src" / "app"), str(ROOT / "src")]
os.chdir(ROOT)

from streamlit.testing.v1 import AppTest  # noqa: E402

import imap_fetch  # noqa: E402
from checker import check  # noqa: E402
from model_api import load_model, score_bytes  # noqa: E402

MODEL = load_model()


def message(links=0):
    urls = " ".join(f"https://example.com/{i}" for i in range(links))
    return f"From: a@example.com\nSubject: hi\n\nHello {urls}".encode()


class CheckerTest(unittest.TestCase):
    def test_non_email_input_gets_no_verdict(self):
        for raw in (b"", bytes(range(256)) * 8, None, b"x" * (imap_fetch.MAX_BYTES + 1)):
            self.assertEqual(check(raw, MODEL)["verdict"], "could not check")

    def test_same_score_as_the_model_api(self):
        for path in Path("examples").glob("*.eml"):
            raw = path.read_bytes()
            self.assertEqual(check(raw, MODEL)["score"], score_bytes(raw, MODEL)["score"])

    def test_link_warning(self):
        self.assertTrue(check(message(links=100), MODEL)["warnings"])
        self.assertFalse(check(message(links=3), MODEL)["warnings"])


class FakeGmail:
    """Stands in for imaplib.IMAP4_SSL and records what the app asked for."""
    calls = []

    def __init__(self, host, port, ssl_context=None, timeout=None):
        FakeGmail.calls = [("connect", host, ssl_context.verify_mode, ssl_context.check_hostname)]

    def login(self, user, password):
        if password != "abcdefghijklmnop":
            raise imaplib.IMAP4.error("bad credentials")

    def select(self, folder, readonly=False):
        self.calls.append(("select", folder, readonly))
        return "OK", [b"2"]

    def search(self, *args):
        return "OK", [b"1 2"]

    def fetch(self, msg_id, query):
        self.calls.append(("fetch", msg_id, query))
        if query == "(RFC822.SIZE)":
            size = imap_fetch.MAX_BYTES + 1 if msg_id == b"2" else 50
            return "OK", [b"%s (RFC822.SIZE %d)" % (msg_id, size)]
        return "OK", [(b"header", message()), b")"]

    def logout(self):
        pass


@mock.patch("imaplib.IMAP4_SSL", FakeGmail)
class FetchTest(unittest.TestCase):
    def test_read_only_newest_first_and_skips_large(self):
        out = imap_fetch.fetch_recent("a@gmail.com", "abcd efgh ijkl mnop")
        self.assertEqual(out, [("2", None), ("1", message())])
        self.assertEqual(FakeGmail.calls[0][2:], (2, True))  # certificate and host name verified
        self.assertIn(("select", "INBOX", True), FakeGmail.calls)
        self.assertNotIn(("fetch", b"2", "(BODY.PEEK[])"), FakeGmail.calls)

    def test_wrong_password(self):
        with self.assertRaisesRegex(imap_fetch.MailError, "app password"):
            imap_fetch.fetch_recent("a@gmail.com", "wrong")


class UiTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = os.path.join(tmp.name, "test.db")
        env = mock.patch.dict(os.environ, {"SPAMCHECK_DB": self.db})
        env.start()
        self.addCleanup(env.stop)

    def test_samples_then_correction(self):
        app = AppTest.from_file(str(ROOT / "src" / "app" / "main.py"), default_timeout=30).run()
        app.sidebar.radio[0].set_value("Sample emails").run()
        app.sidebar.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "3")
        next(b for b in app.button if b.label == "This is spam").click().run()
        self.assertFalse(app.exception)
        con = sqlite3.connect(self.db)
        self.addCleanup(con.close)
        self.assertEqual(con.execute("SELECT COUNT(*) FROM decisions").fetchone()[0], 3)
        self.assertEqual(con.execute("SELECT user_label FROM corrections").fetchall(), [("spam",)])


if __name__ == "__main__":
    unittest.main()
