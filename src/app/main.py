"""Spam check app. Flags suspected spam in Gmail (read-only) or in .eml files.

It never moves, deletes, hides, or marks mail as read. Start it with ./run.sh
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))  # for model_api.py and features.py
os.chdir(ROOT)  # model_api.py opens models/ by relative path

from checker import check  # noqa: E402
from imap_fetch import FOLDERS, MailError, fetch_recent  # noqa: E402
from model_api import load_model  # noqa: E402
from storage import log_decisions, record_correction  # noqa: E402

LABELS = {"suspected spam": "⚠️ Suspected spam", "not flagged": "✅ Not flagged",
          "could not check": "❔ Could not check"}
GMAIL, UPLOAD, SAMPLES = "My Gmail", "Upload .eml files", "Sample emails"


@st.cache_resource
def get_model():
    return load_model()


def run_check(messages, source, started):
    """messages: list of (id, raw). Scores them once and keeps the results for this session."""
    items = [dict(check(raw, model), id=mid) for mid, raw in messages]
    st.session_state.update(items=items, source=source, seconds=time.perf_counter() - started,
                            corrected={}, batch=st.session_state.get("batch", 0) + 1)
    try:
        log_decisions(items, model, source)
    except Exception:
        st.warning("The decision log could not be written.")


def clear_results():
    for key in ("items", "source", "seconds", "corrected"):
        st.session_state.pop(key, None)


def sidebar():
    with st.sidebar:
        st.header("Check mail")
        source = st.radio("Where is the mail?", [GMAIL, UPLOAD, SAMPLES])
        if source == GMAIL:
            gmail_form()
        elif source == UPLOAD:
            files = st.file_uploader("Email files (.eml)", type=["eml"], accept_multiple_files=True)
            if st.button("Check files", type="primary", disabled=not files):
                started = time.perf_counter()
                run_check([(f.name, f.getvalue()) for f in files], "upload", started)
        else:
            st.caption("Made-up example messages. No sign-in needed.")
            if st.button("Check samples", type="primary"):
                started = time.perf_counter()
                run_check([(p.name, p.read_bytes()) for p in sorted(Path("examples").glob("*.eml"))],
                          "samples", started)
        if st.session_state.get("items"):
            st.button("Clear results", on_click=clear_results)


def gmail_form():
    with st.form("gmail"):
        address = st.text_input("Gmail address")
        password = st.text_input("App password", type="password",
                                 help="Kept in memory only. It is never written to disk.")
        folder = st.selectbox("Folder", list(FOLDERS))
        count = st.slider("Newest messages to check", 5, 100, 20, step=5)
        submitted = st.form_submit_button("Check mail", type="primary")

    with st.expander("How to get an app password"):
        st.markdown(
            "1. Turn on [2-Step Verification](https://myaccount.google.com/signinoptions/two-step-verification).\n"
            "2. Open [App passwords](https://myaccount.google.com/apppasswords), type a name such as "
            "*Spam check*, and copy the 16-character code.\n"
            "3. Paste it above.\n\n"
            "An app password can access your whole mailbox. This app only reads. "
            "Delete the app password on the same page when you are done.\n\n"
            "Some school and work accounts do not allow app passwords.")

    if submitted:
        if not address or not password:
            st.error("Enter your Gmail address and an app password.")
            return
        clear_results()
        started = time.perf_counter()
        try:
            with st.spinner("Reading your mail..."):
                messages = fetch_recent(address, password, folder, count)
        except MailError as exc:
            st.error(str(exc))
            return
        if not messages:
            st.info(f"The {folder} folder is empty.")
            return
        run_check(messages, "gmail", started)


def results(items):
    verdicts = [i["verdict"] for i in items]
    cols = st.columns(4)
    cols[0].metric("Checked", len(items))
    cols[1].metric("Suspected spam", verdicts.count("suspected spam"))
    cols[2].metric("Not flagged", verdicts.count("not flagged"))
    cols[3].metric("Could not check", verdicts.count("could not check"))
    st.caption(f"Took {st.session_state['seconds']:.2f} s. In testing, about 1 in 4 legitimate messages "
               "was flagged, so look at a flagged message before acting on it.")

    only = st.checkbox("Show only suspected spam and unchecked messages")
    shown = [i for i in items if not only or i["verdict"] != "not flagged"]
    shown.sort(key=lambda i: list(LABELS).index(i["verdict"]))  # flagged first; stable, so newest first within
    if not shown:
        st.success("Nothing was flagged.")
        return

    table = pd.DataFrame([{"Verdict": LABELS[i["verdict"]], "Spam score": i["score"],
                           "From": i["sender"], "Subject": i["subject"],
                           "Note": "Many links" if i["warnings"] else ""} for i in shown])
    event = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun",
                         selection_mode="single-row", key=f"table-{st.session_state['batch']}-{only}",
                         column_config={"Spam score": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Select a row with the box on its left to see the message.")
    rows = event.selection.rows
    detail(shown[rows[0] if rows and rows[0] < len(shown) else 0])


def detail(item):
    st.divider()
    st.subheader(LABELS[item["verdict"]])
    # Sender, subject and body come from the sender of the mail: show them as plain text only.
    st.text(f"From:    {item['sender']}\nSubject: {item['subject']}")

    if item["status"] != "scored":
        st.warning(f"Could not check this message: {item['reason']}. Look at it yourself.")
        return

    for warning in item["warnings"]:
        st.warning(warning)
    st.write(f"Spam score **{item['score']:.2f}** on a 0 to 1 scale. Messages at {model.threshold} "
             "or above are flagged. The score is not a probability.")
    if item["unusual"]:
        st.write("These features are unusual compared with legitimate mail. They are not the reasons "
                 "the model scored this message.")
        for line in item["unusual"]:
            st.markdown(f"- {line}")

    with st.expander("Message text"):
        st.text(item["preview"] or "(no readable text)")

    corrected = st.session_state["corrected"]
    done = corrected.get(item["id"])
    left, right, _ = st.columns([1, 1, 3])
    choice = None
    if left.button("This is spam", disabled=bool(done)):
        choice = "spam"
    if right.button("This is not spam", disabled=bool(done)):
        choice = "not spam"
    if choice:
        record_correction(item, choice, model)
        corrected[item["id"]] = choice
        st.rerun()
    if done:
        st.success(f"Recorded as {done}. This does not change the model or your mailbox.")


st.set_page_config(page_title="Spam check", page_icon="📨", layout="wide")
st.title("Spam check")
st.caption("Flags suspected spam. Runs on this computer. Nothing is moved, deleted, or marked as read.")

try:
    model = get_model()
except Exception as exc:
    st.error(f"The model could not be loaded: {exc}")
    st.stop()

sidebar()
if st.session_state.get("items"):
    results(st.session_state["items"])
else:
    st.info("Choose where the mail is in the sidebar. To try the app without signing in, "
            "pick **Sample emails**.")
