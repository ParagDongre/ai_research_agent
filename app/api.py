"""REST + SSE endpoints for version 2.0."""
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app import sse
from app.config import settings
from app.db import Database
from app.graph import build_graph
from app.llm import UNTRUSTED, get_model
from app.rag.store import ResearchStore
from app.schemas import AskRequest, DocumentRequest, ResearchRequest
from app.tools.registry import SourceRegistry

router = APIRouter()
STATIC = Path(__file__).resolve().parent.parent / "static"


@lru_cache
def database():
    db = Database()  # first use happens before this process creates any session
    db.mark_interrupted()
    return db


@lru_cache
def store():
    return ResearchStore()


def require_keys(names):
    missing = [n for n in settings.missing_keys() if n in names]
    if missing:
        raise HTTPException(503, f"Server is missing: {', '.join(missing)}. See .env.example.")


def run_session(session_id, objective, emit, model=None):
    registry = SourceRegistry()
    sources_sent = 0

    def emit_and_sources(stage, message, **extra):
        nonlocal sources_sent
        emit(stage, message, **extra)
        for source in registry.sources[sources_sent:]:
            emit("source", source["title"], source=source)
        sources_sent = len(registry.sources)

    try:
        graph = build_graph(model or get_model(), store(), registry, emit_and_sources)
        state = graph.invoke({"session_id": session_id, "objective": objective})
    except Exception:
        database().finish(session_id, "failed", "", registry.sources)
        raise
    database().finish(session_id, state["status"], state["report"], registry.sources)
    return database().get(session_id)


@router.get("/")
def home():
    return FileResponse(STATIC / "app.html")


@router.get("/api/health")
def health():
    return {"status": "ok", "model": settings.model, "missing_keys": settings.missing_keys(),
            "page_extraction": bool(settings.firecrawl_api_key)}


@router.post("/api/sessions", status_code=201)
def create_session(body: ResearchRequest):
    require_keys({"GROQ_API_KEY", "TAVILY_API_KEY"})
    return {"id": database().create(body.objective.strip())}


@router.get("/api/sessions")
def list_sessions():
    return database().list()


def _session(session_id):
    session = database().get(session_id)
    if not session:
        raise HTTPException(404, "Unknown session")
    return session


@router.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    return _session(session_id)


_running = set()
MAX_RUNNING = 2  # protects free-tier quotas


@router.get("/api/sessions/{session_id}/stream")
def stream_session(session_id: str):
    session = _session(session_id)
    # EventSource reconnects automatically, so never start the same paid job twice.
    if session["status"] != "running" or session_id in _running:
        raise HTTPException(409, "Session already started")
    if len(_running) >= MAX_RUNNING:
        database().finish(session_id, "rejected", "Server busy. Start the research again shortly.", [])
        raise HTTPException(429, "Too many research jobs running")
    _running.add(session_id)

    def work(emit):
        try:
            return run_session(session_id, session["objective"], emit)
        finally:
            _running.discard(session_id)

    return sse.stream(work)


@router.post("/api/sessions/{session_id}/documents", status_code=201)
def add_document(session_id: str, body: DocumentRequest):
    """Ingest your own text into a finished session so follow-ups can use it."""
    session = _session(session_id)
    if session["status"] == "running":
        raise HTTPException(409, "Wait for the research to finish")
    url = f"upload://{quote(body.name)}"
    sources = session["sources"]
    source = next((s for s in sources if s["url"] == url), None)
    if not source:
        number = 1 + sum(s["id"].startswith("D") for s in sources)
        source = {"id": f"D{number}", "url": url, "title": body.name}
        sources.append(source)
    chunks = store().add(session_id, source, body.text, replace=True)
    database().finish(session_id, session["status"], session["report"], sources)
    return {"source": source, "chunks": chunks}


ASK_SYSTEM = ("Answer only from the sources. Cite them as [S1]. If they do not contain the answer, "
              "say so plainly. " + UNTRUSTED)


def answer_question(session_id, question, model=None):
    """RAG follow-up: embed the question, retrieve chunks, answer from them."""
    hits = store().search(session_id, question, k=6)
    if not hits:
        return {"answer": "No stored research is available for this session.", "sources": []}
    context = "\n\n".join(f"[{h['source_id']}] {h['text'][:700]}" for h in hits)
    reply = (model or get_model()).invoke(
        [("system", ASK_SYSTEM), ("human", f"Question: {question}\n<sources>\n{context}\n</sources>")])
    used = {h["source_id"]: {"id": h["source_id"], "title": h["title"], "url": h["url"]} for h in hits}
    return {"answer": reply.content, "sources": list(used.values())}


@router.post("/api/sessions/{session_id}/ask")
def ask(session_id: str, body: AskRequest):
    require_keys({"GROQ_API_KEY"})
    _session(session_id)
    try:
        return answer_question(session_id, body.question)
    except Exception:
        raise HTTPException(502, "The answer could not be generated. Try again shortly.")
