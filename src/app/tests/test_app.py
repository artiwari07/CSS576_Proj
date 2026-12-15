"""Run from the project root: .venv/bin/python -m unittest discover src/app/tests"""
import imaplib
import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src" / "app"), str(ROOT / "src")]
os.chdir(ROOT)

from streamlit.testing.v1 import AppTest  # noqa: E402

import imap_fetch  # noqa: E402
from checker import LEVELS, check, explain  # noqa: E402
from mail_files import read_files  # noqa: E402
from model_api import load_model, score_bytes  # noqa: E402

MODEL = load_model()


def message(links=0, number=""):
    urls = " ".join(f"https://example.com/{i}" for i in range(links))
    return f"From: a@example.com\nSubject: hi {number}\n\nHello {urls}".encode()


class CheckerTest(unittest.TestCase):
    def test_non_email_input_gets_no_verdict(self):
        for raw in (b"", bytes(range(256)) * 8, None, b"x" * (imap_fetch.MAX_BYTES + 1)):
            self.assertEqual(check(raw, MODEL)["verdict"], "could not check")

    def test_same_score_as_the_model_api(self):
        for path in Path("examples").glob("*.eml"):
            raw = path.read_bytes()
            self.assertEqual(check(raw, MODEL)["score"], score_bytes(raw, MODEL)["score"])

    def test_explanation_does_not_change_the_result(self):
        item = check(Path("examples/legit_plain.eml").read_bytes(), MODEL)
        before = (item["score"], item["verdict"], dict(item["features"]))
        explain(item, MODEL)
        self.assertEqual((item["score"], item["verdict"], item["features"]), before)

    def test_signs_are_plain_words(self):
        item = check(Path("examples/offer_html.eml").read_bytes(), MODEL)
        signs = explain(item, MODEL)
        self.assertTrue(any("sales words" in sign for sign in signs))
        self.assertTrue(any("capital letters" in sign for sign in signs))
        self.assertFalse(any("score" in sign or "_" in sign for sign in signs))

    def test_link_warning(self):
        self.assertTrue(check(message(links=100), MODEL)["warnings"])
        self.assertFalse(check(message(links=3), MODEL)["warnings"])


class MailFileTest(unittest.TestCase):
    def test_mbox_is_split_and_newest_come_first(self):
        def mail(day):
            return (f"From: a@example.com\nSubject: day {day}\nDate: {day} Dec 2026 10:00:00 +0000\n\n"
                    f"hello\n>From the start\n").encode()
        box = b"".join(b"From 1@x Mon Dec 07 10:00:00 2026\n" + mail(day) for day in (3, 9, 5))
        messages, found = read_files([("all.mbox", box), ("one.eml", mail(7))], limit=3)
        self.assertEqual(found, 4)
        self.assertEqual([raw for _, raw in messages], [mail(9), mail(7), mail(5)])

    def test_windows_line_endings_and_non_email(self):
        box = b"From x\r\nFrom: a@example.com\r\n\r\nhi\r\nFrom y\r\nFrom: b@example.com\r\n\r\nyo\r\n"
        messages, found = read_files([("mbox", box)], limit=10)
        self.assertEqual(found, 2)
        self.assertTrue(all(check(raw, MODEL)["status"] == "scored" for _, raw in messages))
        junk, _ = read_files([("photo.jpg", bytes(range(256)))], limit=10)
        self.assertEqual(check(junk[0][1], MODEL)["verdict"], "could not check")


class LevelTest(unittest.TestCase):
    def test_slider_numbers_match_the_test_predictions(self):
        d = pd.read_csv("results/test_predictions.csv")
        for cutoff, legitimate, spam in LEVELS.values():
            flagged = d.spam_score >= (MODEL.threshold if cutoff is None else cutoff)
            self.assertEqual(f"{flagged[d.label == 'ham'].mean():.1%}", legitimate)
            self.assertEqual(f"{flagged[d.label == 'spam'].mean():.1%}", spam)


LIST_ANSWER = [
    b'(\\HasNoChildren) "/" "INBOX"',
    b'(\\Noselect \\HasChildren) "/" "[Gmail]"',
    b'(\\All \\HasNoChildren) "/" "[Gmail]/All Mail"',
    b'(\\Junk \\HasNoChildren) "/" "[Gmail]/Spam"',
    b'(\\HasNoChildren) "/" "Work/Reports"',
    b'(\\HasNoChildren) "/" "Caf&AOk-"',
]


class FakeGmail:
    """Stands in for imaplib.IMAP4_SSL and records what the app asked for. Messages 1 to 7 exist; 2 is too large."""
    calls = []
    forget = set()  # messages left out of a batch answer

    def __init__(self, host, port, ssl_context=None, timeout=None):
        FakeGmail.calls = [("connect", host, ssl_context.verify_mode, ssl_context.check_hostname)]

    def login(self, user, password):
        if password != "abcdefghijklmnop":
            raise imaplib.IMAP4.error("bad credentials")

    def list(self):
        return "OK", LIST_ANSWER

    def select(self, folder, readonly=False):
        self.calls.append(("select", folder, readonly))
        return "OK", [b"7"]

    def search(self, charset, *criteria):
        self.calls.append(("search",) + criteria)
        return "OK", [b"1 2 3 4 5 6 7"]

    def fetch(self, message_set, query):
        self.calls.append(("fetch", message_set, query))
        numbers = message_set.split(",")
        if query == "(RFC822.SIZE)":
            return "OK", [b"%s (RFC822.SIZE %d)" % (
                n.encode(), imap_fetch.MAX_BYTES + 1 if n == "2" else 50) for n in numbers]
        answer = []
        for n in numbers:
            if n not in self.forget or len(numbers) == 1:
                answer += [(b"%s (BODY[] {%d}" % (n.encode(), len(message(number=n))), message(number=n)), b")"]
        return "OK", answer

    def logout(self):
        pass


@mock.patch("imaplib.IMAP4_SSL", FakeGmail)
class FetchTest(unittest.TestCase):
    def setUp(self):
        FakeGmail.forget = set()

    def fetch(self, **options):
        return imap_fetch.fetch_recent("a@gmail.com", "abcd efgh ijkl mnop", **options)

    def test_read_only_newest_first_and_skips_large(self):
        result = self.fetch()
        expected = [(str(n), None if n == 2 else message(number=str(n))) for n in range(7, 0, -1)]
        self.assertEqual(result.messages, expected)
        self.assertEqual(result.total, 7)
        self.assertEqual(FakeGmail.calls[0][2:], (2, True))  # certificate and host name verified
        self.assertIn(("select", '"INBOX"', True), FakeGmail.calls)
        bodies = [call for call in FakeGmail.calls if call[0] == "fetch" and call[2] == "(BODY.PEEK[])"]
        self.assertEqual([call[1] for call in bodies], ["1,3,4,5,6,7"])  # the large message is not downloaded

    def test_folders_and_labels(self):
        self.assertEqual(self.fetch().folders, [
            ("Inbox", "INBOX"), ("All Mail", "[Gmail]/All Mail"), ("Spam", "[Gmail]/Spam"),
            ("Café", "Caf&AOk-"), ("Work/Reports", "Work/Reports")])  # "[Gmail]" cannot be opened, so it is left out

    def test_unread_and_dates_become_search_criteria(self):
        self.fetch(unread_only=True, since=date(2026, 12, 1), until=date(2026, 12, 15))
        self.assertIn(("search", "UNSEEN", "SINCE", "01-Dec-2026", "BEFORE", "16-Dec-2026"), FakeGmail.calls)
        self.fetch()
        self.assertIn(("search", "ALL"), FakeGmail.calls)

    def test_few_requests_and_progress(self):
        with mock.patch.object(imap_fetch, "BATCH_MESSAGES", 2):
            seen = []
            self.fetch(progress=lambda *a: seen.append(a))
        fetches = [call for call in FakeGmail.calls if call[0] == "fetch"]
        self.assertEqual(len(fetches), 1 + 3)  # one for the sizes, then three batches of at most two
        self.assertEqual(seen, [(3, 7), (5, 7), (7, 7)])

    def test_message_missing_from_a_batch_is_asked_for_on_its_own(self):
        FakeGmail.forget = {"4"}
        out = dict(self.fetch().messages)
        self.assertEqual(out["4"], message(number="4"))
        self.assertIn(("fetch", "4", "(BODY.PEEK[])"), FakeGmail.calls)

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

    def start(self):
        return AppTest.from_file(str(ROOT / "src" / "app" / "main.py"), default_timeout=30).run()

    def click(self, app, label):
        next(b for b in app.button if b.label == label).click().run()
        self.assertFalse(app.exception)

    def run_demo(self, app):
        app.radio[0].set_value("Demo").run()
        self.click(app, "Run demo")

    def fresh_page(self, app):
        """The same session in a new AppTest, which otherwise trips over widgets from the start page."""
        page = AppTest.from_file(str(ROOT / "src" / "app" / "main.py"), default_timeout=30)
        for key in ("items", "source", "seconds", "selected", "batch", "login"):
            page.session_state[key] = app.session_state[key]
        return page.run()

    def open_first(self, app):
        next(b for b in app.button if b.label == "Open").click().run()
        self.assertFalse(app.exception)

    def test_nothing_is_open_until_chosen_and_it_stays_open_after_a_review(self):
        app = self.start()
        self.run_demo(app)
        self.assertEqual(len(app.subheader), 0)
        self.open_first(app)
        opened = app.session_state["selected"]
        for label in ("This is not spam", "Undo", "This is spam"):
            self.click(app, label)
            self.assertEqual(app.session_state["selected"], opened)
            self.assertEqual(len(app.subheader), 1)
        self.click(app, "Close")
        self.assertEqual(len(app.subheader), 0)

    def test_samples_slider_then_correction(self):
        app = self.start()
        self.run_demo(app)
        self.assertEqual([m.value for m in app.metric[:2]], ["3", "1"])
        app.select_slider[0].set_value("Strictest").run()
        self.assertEqual(app.metric[1].value, "2")
        self.open_first(app)
        self.click(app, "This is spam")
        con = sqlite3.connect(self.db)
        self.addCleanup(con.close)
        self.assertEqual(con.execute("SELECT COUNT(*) FROM decisions").fetchone()[0], 3)
        self.assertEqual(con.execute("SELECT user_label, threshold FROM corrections").fetchall(),
                         [("spam", 0.07)])

    def test_review_changes_the_verdict_is_remembered_and_can_be_undone(self):
        app = self.start()
        self.run_demo(app)
        self.open_first(app)
        self.click(app, "This is not spam")
        self.assertEqual(app.metric[1].value, "0")
        self.assertIn("Not spam (your review)", app.subheader[0].value)
        again = self.start()
        self.run_demo(again)
        self.assertEqual(again.metric[1].value, "0")
        self.click(app, "Undo")
        self.assertEqual(app.metric[1].value, "1")

    @mock.patch("imaplib.IMAP4_SSL", FakeGmail)
    def test_check_another_folder_without_signing_in_again(self):
        app = self.start()
        app.text_input[0].input("a@gmail.com")
        app.text_input[1].input("abcd efgh ijkl mnop")
        self.click(app, "Check mail")
        app = self.fresh_page(app)
        app.select_slider[0].set_value("Relaxed").run()
        next(s for s in app.selectbox if s.label == "Folder or label").set_value("Spam")
        next(s for s in app.selectbox if s.label == "Time period").set_value("Last 7 days")
        app.checkbox[0].check()
        self.click(app, "Check again")
        self.assertIn(("select", '"[Gmail]/Spam"', True), FakeGmail.calls)
        since = (date.today() - timedelta(days=7)).strftime("%d-%b-%Y")
        self.assertIn(("search", "UNSEEN", "SINCE", since), FakeGmail.calls)
        self.assertEqual(app.select_slider[0].value, "Relaxed")
        self.click(app, "Sign out")
        self.assertNotIn("login", app.session_state)

    def test_normal_password_is_never_sent(self):
        with mock.patch("imaplib.IMAP4_SSL") as server:
            app = self.start()
            app.text_input[0].input("a@gmail.com")
            app.text_input[1].input("MyRealPassw0rd!")
            self.click(app, "Check mail")
            self.assertIn("not an app password", app.error[0].value)
            server.assert_not_called()


if __name__ == "__main__":
    unittest.main()
