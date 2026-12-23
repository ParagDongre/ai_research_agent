"""Streamlit front end. All research logic is the unchanged code in app/ and pass1_agent.py.

Run locally: streamlit run streamlit_app.py
"""
import os
import queue
import re
import threading
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="AI Research & Intelligence Agent")

# Streamlit "secrets" must become environment variables BEFORE app.config is imported.
try:
    for _name, _value in st.secrets.items():
        if isinstance(_value, (str, int)):
            os.environ[_name] = str(_value)
except FileNotFoundError:  # local run: keys come from .env
    pass

from fastapi import HTTPException  # noqa: E402
from pydantic import ValidationError  # noqa: E402

import pass1_agent  # noqa: E402
from app import api  # noqa: E402
from app.schemas import AskRequest, DocumentRequest, ResearchRequest  # noqa: E402

ROOT = Path(__file__).parent


def safe_markdown(text):
    """Stop '$10 ... $20' rendering as maths, and keep web text from embedding images or links."""
    st.markdown(str(text).replace("$", "\\$").replace("![", "!\\[").replace("](", "]\\("))


def error_text(exc):
    if isinstance(exc, HTTPException):
        return str(exc.detail)
    if isinstance(exc, ValidationError):
        first = exc.errors()[0]
        return f"{first['loc'][0]}: {first['msg']}"
    return str(exc) if isinstance(exc, RuntimeError) else "Unexpected server error"


def run_with_progress(work, on_event):
    """Like app/sse.py: work in a thread, draw its progress here. A page reload does not cancel it."""
    events = queue.Queue()

    def emit(stage, message, **extra):
        events.put(("progress", {"stage": stage, "message": message, **extra}))

    def run():
        try:
            events.put(("result", work(emit)))
        except Exception as exc:
            api.sse.log.exception("job failed")
            events.put(("error", exc))

    threading.Thread(target=run, daemon=True).start()
    while True:
        kind, payload = events.get()
        if kind == "progress":
            on_event(payload)
        elif kind == "error":
            raise payload
        else:
            return payload


def show_source(source):
    safe_markdown(f"**[{source['id']}]** {source['title']}  \n{source['url']}")


def start_research(objective):
    session_id = api.create_session(ResearchRequest(objective=objective))["id"]
    goal = api.database().get(session_id)["objective"]
    if len(api._running) >= api.MAX_RUNNING:
        api.database().finish(session_id, "rejected", "Server busy. Start the research again shortly.", [])
        raise HTTPException(429, "Too many research jobs running")
    api._running.add(session_id)

    def work(emit):
        try:
            return api.run_session(session_id, goal, emit)
        finally:
            api._running.discard(session_id)

    with st.status("Researching...", expanded=True) as status:
        sources = st.expander("Sources collected", expanded=True)

        def on_event(event):
            if event["stage"] == "source":
                with sources:
                    show_source(event["source"])
                return
            if event["stage"] != "tool":
                status.update(label=f"Stage: {event['stage']}")
            (st.error if event.get("status") == "error" else st.text)(event["message"])

        result = run_with_progress(work, on_event)
        status.update(label=f"Stage: {result['status']}",
                      state="complete" if result["status"] == "completed" else "error")
    st.session_state.session_id = session_id
    st.session_state.answers = []


def add_document(session_id):
    upload = st.session_state.get(f"doc-{session_id}")
    if not upload:
        return
    try:
        body = DocumentRequest(name=upload.name, text=upload.getvalue().decode("utf-8", errors="replace"))
        st.session_state.notice = f"Stored {api.add_document(session_id, body)['chunks']} chunks"
    except Exception as exc:
        st.session_state.notice = error_text(exc)


def research_page():
    st.title("AI Research & Intelligence Agent")
    st.write("Plans, searches, reads pages, checks its claims against sources and writes a cited report.")
    missing = api.settings.missing_keys()
    if missing:
        st.error("Server is missing: " + ", ".join(missing))

    with st.form("research"):
        objective = st.text_area("Research objective", max_chars=1000,
                                 placeholder="e.g. Analyse the Indian AI SaaS market: five emerging competitors")
        submitted = st.form_submit_button("Run research")
    if submitted:
        try:
            start_research(objective)
        except Exception as exc:
            st.error(error_text(exc))

    session_id = st.session_state.get("session_id")
    session = api.database().get(session_id) if session_id else None
    if session:
        with st.expander(f"Sources collected ({len(session['sources'])})"):
            for source in session["sources"]:
                show_source(source)
        st.subheader("Report")
        safe_markdown(session["report"] or "No report saved for this session.")

        st.subheader("Ask a follow-up")
        st.file_uploader("Add your own .txt or .md document", type=["txt", "md"],
                         key=f"doc-{session_id}", on_change=add_document, args=(session_id,))
        if "notice" in st.session_state:
            st.info(st.session_state.pop("notice"))
        with st.form("ask", clear_on_submit=True):
            question = st.text_input("Question", max_chars=600)
            asked = st.form_submit_button("Ask")
        if asked:
            try:
                with st.spinner("Searching stored research..."):
                    reply = api.ask(session_id, AskRequest(question=question))
                st.session_state.setdefault("answers", []).insert(0, (question, reply))
            except Exception as exc:
                st.error(error_text(exc))
        for question, reply in st.session_state.get("answers", []):
            safe_markdown(f"**{question}**")
            safe_markdown(reply["answer"])
            for source in reply["sources"]:
                show_source(source)

    st.subheader("Previous research")
    rows = api.database().list()
    if not rows:
        st.write("None yet")
    for row in rows:
        if st.button(f"{row['objective']} ({row['status']})", key=row["id"], type="tertiary"):
            st.session_state.session_id = row["id"]
            st.session_state.answers = []
            st.rerun()


def buildability_page():
    st.title("Buildability Research Agent")
    st.write("Give the agent an app name. It finds developer docs, reads the evidence and records "
             "the access and toolkit-buildability decision.")
    with st.form("buildability"):
        name = st.text_input("App to research", max_chars=100, placeholder="e.g. HubSpot").strip()
        submitted = st.form_submit_button("Research app")
    if not submitted:
        return
    if len(name) < 2 or not re.fullmatch(r"[\w .&()+,'/-]+", name):
        st.error("Use an app name, not a URL or special characters.")
        return

    def work(emit):
        emit("start", f"Starting research for {name}")
        return pass1_agent.research_app(name, None, emit)

    try:
        with st.status("Researching...", expanded=True):
            record = run_with_progress(work, lambda event: st.text(event["message"]))
    except Exception as exc:
        st.error(f"Research failed: {error_text(exc)}")
        return
    st.subheader(str(record.get("app", name)))
    for key in ("one_liner", "category", "auth", "self_serve", "surface", "mcp", "verdict",
                "blocker", "confidence", "evidence"):
        safe_markdown(f"**{key.replace('_', ' ').title()}:** {record.get(key, '—')}")


def case_study_page():
    # Our own static file, shown exactly as it is.
    st.iframe(ROOT / "index.html", height=900)


st.navigation([
    st.Page(research_page, title="Research agent", default=True),
    st.Page(buildability_page, title="Buildability agent", url_path="buildability"),
    st.Page(case_study_page, title="Case study", url_path="case-study"),
]).run()
