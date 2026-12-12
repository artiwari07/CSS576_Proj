"""Spam check app. Reads your mailbox over IMAP (read-only), flags suspected spam,
and records corrections. It never moves, deletes, or hides mail.
Run from the project root:  streamlit run src/app.py
"""
from email import message_from_bytes, policy

import pandas as pd
import streamlit as st

from app_core import Model, fetch_recent, open_db, record_correction, score_bytes

st.set_page_config(page_title="Spam check", layout="wide")
st.title("Spam check")
st.caption("Flags suspected spam with a frozen model. Nothing is moved, deleted, or hidden. "
           "Scores are uncalibrated.")


@st.cache_resource
def load_model():
    return Model()


model = load_model()
con = open_db()

with st.sidebar:
    st.header("Mailbox")
    host = st.text_input("IMAP host", "imap.gmail.com")
    user = st.text_input("Email address")
    password = st.text_input("App password (not stored)", type="password")
    folder = st.text_input("Folder", "INBOX")
    count = st.number_input("Messages to check", min_value=5, max_value=100, value=20)
    if st.button("Check mail"):
        if not user or not password:
            st.error("Enter your address and an app password.")
        else:
            try:
                st.session_state["messages"] = fetch_recent(host, user, password, folder, int(count))
            except Exception as exc:
                st.error(f"Could not read the mailbox: {exc}")

messages = st.session_state.get("messages", [])
if not messages:
    st.info("Enter your mailbox details in the sidebar and press Check mail.")
    st.stop()

scored, rows = {}, []
for mid, raw in messages:
    result = score_bytes(raw, model)
    try:
        subject = str(message_from_bytes(raw, policy=policy.default).get("Subject", "") or "")
    except Exception:
        subject = ""
    scored[mid] = (raw, result, subject)
    rows.append({"message": mid, "subject": subject[:90],
                 "score": result.get("score"),
                 "verdict": result.get("verdict", "unscored")})

st.subheader(f"{len(rows)} messages")
st.dataframe(pd.DataFrame(rows), hide_index=True)

pick = st.selectbox("Open a message", list(scored),
                    format_func=lambda m: f"{m}: {scored[m][2][:70]}")
raw, result, subject = scored[pick]
st.markdown(f"**{subject}**")

if result["status"] != "scored":
    st.warning("This message could not be parsed, so it is not scored. Check it yourself.")
else:
    st.write(f"Spam score **{result['score']}** (uncalibrated). Threshold {model.threshold}. "
             f"Verdict: **{result['verdict']}**.")
    st.write("Features above the range of legitimate training mail. This is not the model's "
             "reasoning, only what is unusual:")
    if result["unusual"]:
        for line in result["unusual"]:
            st.write(f"- {line}")
    else:
        st.write("- none")

    c1, c2 = st.columns(2)
    if c1.button("This is spam"):
        record_correction(con, raw, result, "spam", model)
        st.success("Recorded. Corrections are reviewed before any use.")
    if c2.button("This is not spam"):
        record_correction(con, raw, result, "ham", model)
        st.success("Recorded. Corrections are reviewed before any use.")
