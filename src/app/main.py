"""Spam check app. Flags suspected spam in Gmail (read-only) or in .eml files.

It never moves, deletes, hides, or marks mail as read. Start it with ./run.sh
"""
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))  # for model_api.py and features.py
os.chdir(ROOT)  # model_api.py opens models/ by relative path

from checker import LEVELS, apply_cutoff, check, explain  # noqa: E402
from imap_fetch import MailError, fetch_recent  # noqa: E402
from mail_files import read_files  # noqa: E402
from model_api import load_model  # noqa: E402
from storage import (delete_review, load_reviews, log_decisions, message_key,  # noqa: E402
                     record_correction)

LABELS = {"suspected spam": "⚠️ Suspected spam", "not flagged": "✅ Not flagged",
          "could not check": "❔ Could not check"}
LEVEL_HELP = {"Relaxed": "flags only the clearest spam. Some spam will get through.",
              "Balanced": "flags less normal mail, and misses a little more spam.",
              "Default": "catches almost all spam, but may also flag normal mail.",
              "Strictest": "flags the most, including much normal mail."}
REVIEWED = {"spam": "⚠️ Spam (your review)", "not spam": "✅ Not spam (your review)"}
MAX_MESSAGES = 200
GMAIL, UPLOAD, DEMO = "My Gmail", "Upload mail files", "Demo"
APP_PASSWORD_HELP = "https://support.google.com/accounts/answer/185833"


@st.cache_resource
def get_model():
    return load_model()


def run_check(messages, source, started):
    """messages: list of (id, raw). Scores them once and keeps the results for this session."""
    # The id is the position: two uploaded files can have the same name.
    items = [dict(check(raw, model), id=number) for number, (_, raw) in enumerate(messages)]
    st.session_state.update(items=items, source=source, seconds=time.perf_counter() - started,
                            selected=None, batch=st.session_state.get("batch", 0) + 1)
    try:
        log_decisions(items, model, source)
    except Exception:
        st.warning("The decision log could not be written.")


def clear_results():
    for key in ("items", "source", "seconds", "selected", "login", "found"):
        st.session_state.pop(key, None)


PERIODS = {"Any time": None, "Last 7 days": 7, "Last 30 days": 30, "Last 12 months": 365, "Choose dates": "custom"}


def check_gmail(address, code, folder, count, unread_only=False, since=None, until=None, folder_name="Inbox"):
    """Fetch and score. On success, remember the sign-in for this session and return True."""
    started = time.perf_counter()
    bar = st.progress(0, text="Connecting to Gmail...")
    try:
        result = fetch_recent(address, code, folder, count, unread_only, since, until,
                              progress=lambda done, total: bar.progress(done / total,
                                                                        text=f"Downloaded {done} of {total}"))
    except MailError as exc:
        st.error(str(exc))
        return False
    finally:
        bar.empty()
    if not result.messages:
        st.info("No messages match. Try another folder, or loosen the dates or the unread filter.")
        return False
    run_check(result.messages, "gmail", started)
    st.session_state["found"] = result.total
    # Held in memory only, so that checking again does not need the app password a second time.
    st.session_state["login"] = {"address": address, "code": code, "folder": folder, "count": count,
                                 "unread": unread_only, "since": since, "until": until,
                                 "folders": result.folders, "folder_name": folder_name}
    return True


def describe(login):
    """The choices behind the messages on screen, in words."""
    text = f"the newest {len(st.session_state['items'])} {'unread ' if login['unread'] else ''}messages in **{login['folder_name']}**"
    if login["since"] and login["until"]:
        text += f" from {login['since']:%-d %b %Y} to {login['until']:%-d %b %Y}"
    elif login["since"]:
        text += f" since {login['since']:%-d %b %Y}"
    return text


def gmail_controls():
    """Which messages to check, on the results page."""
    login = st.session_state["login"]
    st.caption(f"Signed in as {login['address']}")
    names = [shown for shown, _ in login["folders"]]
    with st.container(border=True):
        left, middle, right = st.columns([2, 2, 3])
        folder_name = left.selectbox("Folder or label", names,
                                     index=names.index(login["folder_name"]) if login["folder_name"] in names else 0)
        period = middle.selectbox("Time period", list(PERIODS))
        count = right.slider("Newest messages to check", 5, MAX_MESSAGES, login["count"], step=5)
        unread_only = st.checkbox("Unread only", value=login["unread"])
        since = until = None
        if PERIODS[period] == "custom":
            chosen = st.date_input("From and to", value=(date.today() - timedelta(days=30), date.today()))
            if len(chosen) == 2:
                since, until = chosen
        elif PERIODS[period]:
            since = date.today() - timedelta(days=PERIODS[period])
        if st.button("Check again", type="primary"):
            folder = dict(login["folders"])[folder_name]
            check_gmail(login["address"], login["code"], folder, count, unread_only, since, until, folder_name)
    shown = st.session_state["login"]
    st.write(f"Showing {describe(shown)}.")
    found, checked = st.session_state.get("found", 0), len(st.session_state["items"])
    if found > checked:
        st.info(f"{found:,} messages match. Only the newest {checked} were checked; raise the number "
                f"above (up to {MAX_MESSAGES}) to check more.")


def start_page():
    """Choose where the mail comes from. Shown until there are results."""
    # A radio rather than tabs: its choice is kept by the app, so choosing a file cannot reset it.
    source = st.radio("Where is the mail?", [GMAIL, UPLOAD, DEMO], horizontal=True, key="mode")
    st.divider()
    if source == GMAIL:
        form, steps = st.columns([3, 2], gap="large")
        with steps:
            st.markdown(
                "**First time? Create an app password**\n\n"
                "An app password is a 16-letter code that Google makes for one app. "
                "**It is not your Gmail password.**\n\n"
                "1. Turn on [2-Step Verification](https://myaccount.google.com/signinoptions/two-step-verification).\n"
                "2. Open [App passwords](https://myaccount.google.com/apppasswords), type a name such as "
                "*Spam Checker*, and copy the code.\n"
                "3. Paste it into the form.\n\n"
                "It can access your whole mailbox. This app only reads. Delete it on the same page "
                "when you are done. Some school and work accounts do not allow app passwords.")
        with form:
            gmail_form()
    elif source == UPLOAD:
        upload_form()
    else:
        st.write("See how the app works on 3 made-up example emails that come with it. Your own mail is "
                 "not used.")
        if st.button("Run demo", type="primary"):
            started = time.perf_counter()
            run_check([(p.name, p.read_bytes()) for p in sorted(Path("examples").glob("*.eml"))],
                      "samples", started)
            st.rerun()


def upload_form():
    st.markdown(
        f"Check emails saved on your computer. **Up to 200 MB per file.** The newest {MAX_MESSAGES} "
        "emails are checked.\n\n"
        "- **One email** (`.eml`): in Gmail, open it, then ⋮ > *Download message*.\n"
        "- **Many emails** (`.mbox`): [Google Takeout](https://takeout.google.com) exports your Gmail "
        "(select only *Mail*; it can take a while, then unzip the download). In Apple Mail, use "
        "*Mailbox > Export Mailbox* and pick the file named `mbox` inside the exported folder.")
    # No type filter: Apple Mail's export has no file extension. Non-email input shows "could not check".
    files = st.file_uploader("Mail files", accept_multiple_files=True)
    if st.button("Check files", type="primary", disabled=not files):
        started = time.perf_counter()
        with st.spinner("Checking your files..."):
            messages, found = read_files([(f.name, f.getvalue()) for f in files], MAX_MESSAGES)
            if messages:
                run_check(messages, "upload", started)
        if not messages:
            st.error("No emails were found in those files.")
            return
        st.session_state["found"] = found
        st.rerun()


def gmail_form():
    with st.form("gmail"):
        address = st.text_input("Gmail address")
        password = st.text_input("App password (not your Gmail password)", type="password",
                                 placeholder="16 letters",
                                 help="Kept in memory only. It is never written to disk.")
        st.markdown(f"[What is an app password, and how do I get one?]({APP_PASSWORD_HELP})")
        count = st.slider("Newest messages to check", 5, MAX_MESSAGES, 20, step=5)
        submitted = st.form_submit_button("Check mail", type="primary")

    if submitted:
        code = "".join(password.split())
        if not address or not code:
            st.error("Enter your Gmail address and an app password.")
            return
        # A normal password typed by mistake is stopped here and never sent.
        if not (len(code) == 16 and code.isascii() and code.isalpha()):
            st.error("That is not an app password, which is 16 letters. Do not use your Gmail "
                     "password. Nothing was sent.")
            return
        if check_gmail(address, code, "INBOX", count):
            st.rerun()


def sensitivity():
    """The slider. Returns the cutoff: messages scoring at or above it are flagged."""
    level = st.select_slider("How strict should the check be?", list(LEVELS), value="Default")
    st.caption(f"**{level}:** {LEVEL_HELP[level]}")
    cutoff = LEVELS[level][0]
    return model.threshold if cutoff is None else cutoff


def apply_review(item, reviews):
    """The user's answer replaces the app's verdict for that message. The score is unchanged."""
    review = reviews.get(message_key(item["raw"])) if item["status"] == "scored" else None
    verdict = {"spam": "suspected spam", "not spam": "not flagged"}.get(review, item["verdict"])
    return {**item, "app_verdict": item["verdict"], "verdict": verdict, "review": review}


def cell(text):
    """The table can be downloaded as CSV. Stop a spreadsheet running a sender's text as a formula."""
    return "'" + text if text.startswith(("=", "+", "-", "@", "\t", "\r")) else text


def label(item):
    return REVIEWED[item["review"]] if item["review"] else LABELS[item["verdict"]]


def results():
    if st.session_state["source"] == "gmail":
        st.button("Sign out", on_click=clear_results)
        gmail_controls()  # may replace the items, so they are read after this
    else:
        st.button("← Check other mail", on_click=clear_results)
        found, checked = st.session_state.get("found", 0), len(st.session_state["items"])
        if found > checked:
            st.info(f"Your files hold {found:,} emails. Only the newest {checked} were checked.")
    cutoff = sensitivity()
    reviews = load_reviews()
    items = [apply_review(apply_cutoff(i, cutoff, model), reviews) for i in st.session_state["items"]]
    verdicts = [i["verdict"] for i in items]
    cols = st.columns(4)
    cols[0].metric("Checked", len(items))
    cols[1].metric("Suspected spam", verdicts.count("suspected spam"))
    cols[2].metric("Not flagged", verdicts.count("not flagged"))
    cols[3].metric("Could not check", verdicts.count("could not check"))
    st.caption(f"Took {st.session_state['seconds']:.2f} s. A flag can be wrong, so look at a flagged "
               "message before acting on it.")

    only = st.checkbox("Show only suspected spam and unchecked messages")
    shown = [i for i in items if not only or i["verdict"] != "not flagged"]
    # Flagged first. Sorted by the app's verdict so that a row does not move when you review it.
    shown.sort(key=lambda i: list(LABELS).index(i["app_verdict"]))
    if not shown:
        st.success("Nothing was flagged.")
        return

    message_list(shown)
    st.download_button("Download CSV", as_csv(shown), "spam-checker.csv", "text/csv", on_click="ignore",
                       help="The list above, with the app's verdict and your reviews.")
    # Looked up in all items, so the open message stays open if the filter hides its row.
    chosen = next((i for i in items if i["id"] == st.session_state["selected"]), None)
    if chosen:
        detail(chosen)
    else:
        st.info("Press **Open** on a message to see it here.")


def toggle(item_id):
    st.session_state["selected"] = None if st.session_state["selected"] == item_id else item_id


def message_list(shown):
    """A list the app draws itself: it keeps the open message when a verdict changes."""
    widths = [1, 2.8, 3.2, 5]
    for column, title in zip(st.columns(widths), ["", "Verdict", "From", "Subject"]):
        column.caption(title)
    with st.container(height=420):
        for item in shown:
            opened = item["id"] == st.session_state["selected"]
            open_, verdict, sender, subject = st.columns(widths, vertical_alignment="center")
            open_.button("Close" if opened else "Open", key=f"row-{st.session_state['batch']}-{item['id']}",
                         type="primary" if opened else "secondary", on_click=toggle, args=(item["id"],))
            text = label(item) + (" · many links" if item["warnings"] else "")
            verdict.write(f"**{text}**" if opened else text)
            sender.text(shorten(item["sender"]))  # text from the mail: never rendered as markdown
            subject.text(shorten(item["subject"]))


def shorten(text, limit=60):
    return text if len(text) <= limit else text[:limit - 1] + "…"


def as_csv(shown):
    table = pd.DataFrame([{"Verdict": label(i), "App verdict": i["app_verdict"],
                           "Your review": i["review"] or "", "Spam score": i["score"],
                           "From": cell(i["sender"]), "Subject": cell(i["subject"]),
                           "Note": "Many links" if i["warnings"] else ""} for i in shown])
    return table.to_csv(index=False).encode("utf-8-sig")


def why(item):
    """Plain reasons for the app's own verdict, whatever the user has marked since."""
    if item["app_verdict"] != "suspected spam":
        st.markdown("**Why wasn't this flagged?**")
        st.write("We did not find enough signs of spam. Stay careful with links you did not expect.")
        return
    st.markdown("**Why was this flagged?**")
    signs = explain(item, model)
    for sign in signs:
        st.markdown(f"- {sign}")
    if signs:
        st.caption("These are clues, not proof. Check the sender before you decide.")
    else:
        st.write("It looks like spam overall, but we can't point to one clear reason. Check the sender "
                 "and any links before you trust it.")


def detail(item):
    st.divider()
    st.subheader(label(item))
    # Sender, subject and body come from the sender of the mail: show them as plain text only.
    st.text(f"From:    {item['sender']}\nSubject: {item['subject']}")

    if item["status"] != "scored":
        st.warning(f"Could not check this message: {item['reason']}. Look at it yourself.")
        return

    for warning in item["warnings"]:
        st.warning(warning)
    why(item)

    with st.expander("Message text"):
        st.text(item["preview"] or "(no readable text)")

    if item["review"]:
        st.success(f"You marked this as {item['review']}.")
        if st.button("Undo"):
            delete_review(item["raw"])
            st.rerun()
        return
    left, right, _ = st.columns([1, 1, 3])
    choice = None
    if left.button("This is spam"):
        choice = "spam"
    if right.button("This is not spam"):
        choice = "not spam"
    if choice:
        record_correction(item, choice, model)
        st.rerun()


st.set_page_config(page_title="Spam Checker", page_icon="📨", layout="wide")
st.title("Spam Checker")
st.caption("Flags suspected spam. Runs on this computer. Nothing is moved, deleted, or marked as read.")

try:
    model = get_model()
except Exception as exc:
    st.error(f"The spam checker could not start: {exc}")
    st.stop()

if st.session_state.get("items"):
    results()
else:
    start_page()
