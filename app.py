"""Spam Checker: a Streamlit app that labels the emails in your inbox.

Run:  streamlit run app.py
"""
import imaplib
import ssl
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

import mail_client
from classifier import MODEL_PATH, classify_raw, explain, load_model
from preprocess import decode_subject, parse_email

DEMO_DIR = Path(__file__).parent / "demo_emails"

# A fully transparent 1x1 image as the tab icon, so the browser tab shows no favicon.
st.set_page_config(page_title="Spam Checker", page_icon=Image.new("RGBA", (1, 1), (0, 0, 0, 0)), layout="wide")
st.title("Spam Checker")
st.caption("University of Washington Bothell, CSS576A Final Project")


@st.cache_resource
def get_model():
    return load_model()


if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python data/download.py` and then `python train.py` first.")
    st.stop()
model = get_model()


def verdict_color(verdict):
    if verdict == "Spam":
        return "background-color: #f8d7da; color: #842029; font-weight: 600"
    return "background-color: #d1e7dd; color: #0f5132; font-weight: 600"


def show_results(messages, key):
    """Classify the messages and show a table plus a per-message explanation."""
    if not messages:
        st.info("No messages found in this folder.")
        return
    verdicts = classify_raw(model, [m["raw"] for m in messages])
    table = pd.DataFrame({
        "Verdict": ["Spam" if is_spam else "Ham" for is_spam, _ in verdicts],
        "Spam probability": [round(p, 3) for _, p in verdicts],
        "From": [m["from"] for m in messages],
        "Subject": [m["subject"] for m in messages],
        "Date": [m["date"] for m in messages],
    })
    n_spam = sum(is_spam for is_spam, _ in verdicts)
    col1, col2, col3 = st.columns(3)
    col1.metric("Messages checked", len(messages))
    col2.metric("Flagged as spam", n_spam)
    col3.metric("Spam threshold", f"{model['threshold']:.2f}")
    # Color only the Verdict cells: red for spam, green for ham.
    styled = table.style.map(verdict_color, subset=["Verdict"]).format({"Spam probability": "{:.3f}"})
    st.dataframe(styled, hide_index=True)

    st.subheader("Why did the model decide that?")
    labels = [f"{i + 1}. {row.Verdict}  {row.Subject[:80]}" for i, row in enumerate(table.itertuples())]
    choice = st.selectbox("Pick a message", range(len(labels)), format_func=lambda i: labels[i], key=f"{key}_pick")
    text, toward_spam, toward_ham = explain(model, messages[choice]["raw"])
    left, right = st.columns(2)
    left.markdown("**Words pushing toward spam**")
    left.dataframe(pd.DataFrame(toward_spam, columns=["word", "weight"]), hide_index=True)
    right.markdown("**Words pushing toward ham**")
    right.dataframe(pd.DataFrame(toward_ham, columns=["word", "weight"]), hide_index=True)
    with st.expander("Text the model saw (after cleaning)"):
        st.write(text[:3000])


def load_demo_messages():
    messages = []
    for path in sorted(DEMO_DIR.glob("*.eml")):
        raw = path.read_bytes()
        msg = parse_email(raw)
        messages.append({"raw": raw, "from": decode_subject(msg.get("From")),
                         "subject": decode_subject(msg.get("Subject")) or "(no subject)",
                         "date": msg.get("Date", "")})
    return messages


inbox_tab, demo_tab, about_tab = st.tabs(["My inbox (IMAP)", "Demo emails", "About the model"])

with inbox_tab:
    with st.form("login"):
        provider = st.selectbox("Email provider", list(mail_client.PROVIDERS))
        host = st.text_input("IMAP server", value=mail_client.PROVIDERS[provider],
                             help="Filled in for you unless you pick Other.")
        username = st.text_input("Email address")
        password = st.text_input("App password", type="password",
                                 help="For Gmail, create one at myaccount.google.com/apppasswords "
                                      "(needs 2-Step Verification). It is only kept in memory.")
        connect_clicked = st.form_submit_button("Connect")
    if connect_clicked:
        # Forget the previous account's session, including any mail already fetched.
        for key in ("imap_login", "folders", "messages", "inbox_pick"):
            st.session_state.pop(key, None)
        try:
            conn = mail_client.connect(host or mail_client.PROVIDERS[provider], username, password)
            try:
                st.session_state["folders"] = mail_client.list_folders(conn)
            finally:
                conn.logout()
            st.session_state["imap_login"] = (host or mail_client.PROVIDERS[provider], username, password)
        except ssl.SSLCertVerificationError as error:
            st.error(f"The server's security certificate could not be verified ({error.verify_message}). "
                     "The app refuses to connect, to protect your password.")
        except (imaplib.IMAP4.error, OSError) as error:
            st.error(f"Login failed: {error}. Check the server, address and app password. "
                     "You can still try the app on the Demo emails tab.")

    if "imap_login" in st.session_state:
        folders = st.session_state["folders"]
        st.success(f"Connected as {st.session_state['imap_login'][1]}")
        folder = st.selectbox("Folder", folders)
        count = st.slider("How many recent messages to check", 10, 200, 50, step=10)
        if st.button("Check messages", type="primary"):
            st.session_state.pop("messages", None)
            try:
                with st.spinner("Fetching mail..."):
                    conn = mail_client.connect(*st.session_state["imap_login"])
                    try:
                        st.session_state["messages"] = mail_client.fetch_recent(conn, folder, count)
                    finally:
                        try:
                            conn.logout()
                        except (imaplib.IMAP4.error, OSError):
                            pass  # the connection may already be gone
            except imaplib.IMAP4.error as error:
                st.error(f"The mail server refused the request: {error}. If your app password was "
                         "revoked or expired, create a new one and connect again.")
            except (OSError, RuntimeError) as error:
                st.error(f"Could not fetch mail: {error}. Check your internet connection and try again.")
        if "messages" in st.session_state:
            show_results(st.session_state["messages"], key="inbox")

with demo_tab:
    st.write(f"Sample emails bundled with the app in `{DEMO_DIR.name}/`, for trying it without logging in.")
    if st.toggle("Show demo results"):
        show_results(load_demo_messages(), key="demo")

with about_tab:
    st.write(f"**Model:** {model['model_name'].replace('_', ' ')} on TF-IDF word and word-pair features")
    st.write(f"**Trained on:** {model['n_train']} emails, including {model['n_own_train']} of your own")
    st.write(f"**Spam threshold:** {model['threshold']:.3f} (chosen so under 1% of real mail is flagged)")
    st.write("**Cross-validation F1:**", {k: round(v, 4) for k, v in model["cv_f1"].items()})
    st.write("Data: SpamAssassin public corpus and Enron-Spam (2002-2006), plus optional mail of your own. "
             "See README.md and DECISIONS.md.")
