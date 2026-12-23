"""Offline tests: the LLM, web APIs and embedding model are replaced by fakes.
Everything else (LangGraph, ChromaDB, SQLite, FastAPI, tool schemas) is real."""
import re
import time

import pytest
from chromadb import EmbeddingFunction
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app import api, sse
from app.agents import quality
from app.db import Database
from app.graph import build_graph
from app.llm import structured
from app.rag.store import ResearchStore, chunk
from app.schemas import Analysis, Finding, Narrative, Plan, Review
from app.tools import web
from app.tools.registry import SourceRegistry

PAGE = "Acme sells an invoicing tool for small businesses. Acme pricing starts at 10 dollars monthly."


class BagOfWords(EmbeddingFunction):
    def __init__(self):
        pass

    def __call__(self, input):
        vectors = []
        for text in input:
            v = [0.01] * 64
            for word in re.findall(r"\w+", text.lower()):
                v[sum(map(ord, word)) % 64] += 1
            vectors.append(v)
        return vectors

    @staticmethod
    def name():
        return "bag-of-words"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return BagOfWords()


class FakeModel:
    """Scripted stand-in for ChatGroq."""

    def __init__(self, reviews=(True,), quote="Acme pricing starts at 10 dollars"):
        self.reviews, self.quote, self.turn = list(reviews), quote, 0

    def with_structured_output(self, schema, **_):
        def invoke(_messages):
            if schema is Plan:
                return Plan(goal="g", tasks=["Acme pricing"])
            if schema is Analysis:
                return Analysis(findings=[Finding(claim="Acme starts at $10", label="verified",
                                                  source_ids=["S1"], quote=self.quote)])
            if schema is Review:
                ok = self.reviews.pop(0) if self.reviews else True
                return Review(sufficient=ok, follow_up_queries=[] if ok else ["more"])
            return Narrative(title="Report", executive_summary="Acme is cheap [S1] [S99].")
        return type("R", (), {"invoke": staticmethod(invoke)})()

    def bind_tools(self, _tools):
        return self

    def invoke(self, messages):
        if messages[-1].__class__.__name__ == "HumanMessage":
            self.turn += 1
            return AIMessage("", tool_calls=[{"name": "web_search", "args": {"query": "acme"}, "id": f"c{self.turn}"}])
        return AIMessage("Answer [S1]")


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "tavily_search",
                        lambda q, n=5: [{"url": "https://acme.example.com", "title": "Acme", "content": PAGE}])
    return ResearchStore(path=str(tmp_path / "chroma"), embedding_function=BagOfWords())


def run(model, store):
    registry, events = SourceRegistry(), []
    graph = build_graph(model, store, registry, lambda s, m, **k: events.append(s), max_rounds=2)
    return graph.invoke({"session_id": "s1", "objective": "Analyse Acme"}), events


def test_full_workflow(store):
    state, events = run(FakeModel(), store)
    assert state["status"] == "completed" and state["rounds"] == 1
    assert "https://acme.example.com" in state["report"] and "[S99]" not in state["report"]
    assert "Source claim" in state["report"]  # 'verified' downgraded: only one domain
    assert "tool" in events


def test_quality_check_loops_back_once_then_stops(store):
    state, _ = run(FakeModel(reviews=(False, False, False)), store)
    assert state["rounds"] == 2 and state["status"] == "completed"


def test_invented_quote_is_rejected(store):
    state, _ = run(FakeModel(quote="Acme has one million paying users"), store)
    assert state["status"] == "failed" and not state["findings"]


def test_search_failure_is_reported(store, monkeypatch):
    def boom(*_a, **_k):
        raise web.ToolError("service returned HTTP 401")
    monkeypatch.setattr(web, "tavily_search", boom)
    state, _ = run(FakeModel(), store)
    assert state["status"] == "failed" and "401" in state["report"]


def test_retrieval_is_session_scoped_and_persistent(tmp_path):
    path = str(tmp_path / "c")
    first = ResearchStore(path=path, embedding_function=BagOfWords())
    first.add("a", {"id": "S1", "url": "https://x.example.com", "title": "x"}, PAGE)
    again = ResearchStore(path=path, embedding_function=BagOfWords())
    assert again.search("a", "pricing")[0]["source_id"] == "S1"
    assert again.search("b", "pricing") == []


def test_chunking_overlaps_and_covers_text():
    text = " ".join(f"Sentence number {i}." for i in range(300))
    pieces = chunk(text, size=500, overlap=100)
    assert len(pieces) > 5 and all(len(p) <= 501 for p in pieces) and pieces[-1].endswith("299.")


def test_url_safety():
    assert web.is_public_url("https://example.com/x")
    for bad in ("file:///etc/passwd", "http://localhost:8000", "http://127.0.0.1", "http://10.0.0.1"):
        assert not web.is_public_url(bad)


def test_retry_on_rate_limit(monkeypatch):
    class R:
        def __init__(self, code):
            self.status_code, self.ok, self.headers = code, code == 200, {}

        def json(self):
            return {"ok": 1}

    replies = [R(429), R(200)]
    monkeypatch.setattr(web.requests, "post", lambda *a, **k: replies.pop(0))
    assert web.post_json("u", headers={}, body={}, sleep=lambda s: None) == {"ok": 1}


def test_grounding_needs_a_real_source():
    analysis = Analysis(findings=[Finding(claim="c", source_ids=["S9"], quote="a long enough quote")])
    supported, unsupported, _ = quality.check_grounding(analysis, [])
    assert not supported and len(unsupported) == 1


def test_sse_keep_alive_does_not_swallow_result():
    body = sse.stream(lambda emit: time.sleep(0.2) or {"x": 1}, poll=0.05)

    async def read():
        return "".join([part async for part in body.body_iterator])

    import asyncio
    text = asyncio.run(read())
    assert ": keep-alive\n\n" in text and 'data: {"type": "result"' in text.split("\n\n")[-2]


def test_api_end_to_end(tmp_path, store, monkeypatch):
    from agent_app import app

    db = Database(str(tmp_path / "app.db"))
    monkeypatch.setattr(api, "database", lambda: db)
    monkeypatch.setattr(api, "store", lambda: store)
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    monkeypatch.setattr(api.settings, "groq_api_key", "test")
    monkeypatch.setattr(api.settings, "tavily_api_key", "test")
    client = TestClient(app)

    assert client.get("/").status_code == 200 and client.get("/buildability").status_code == 200
    assert client.post("/api/sessions", json={"objective": "short"}).status_code == 422
    sid = client.post("/api/sessions", json={"objective": "Analyse Acme pricing"}).json()["id"]
    stream = client.get(f"/api/sessions/{sid}/stream").text
    assert '"stage": "source"' in stream and '"type": "result"' in stream
    assert client.get(f"/api/sessions/{sid}/stream").status_code == 409
    assert client.get(f"/api/sessions/{sid}").json()["status"] == "completed"
    answer = client.post(f"/api/sessions/{sid}/ask", json={"question": "What is the price?"}).json()
    assert answer["sources"][0]["url"] == "https://acme.example.com"
    assert client.get("/api/sessions/nope").status_code == 404
    doc = {"name": "notes.md", "text": "Zebra Corp charges ninety dollars for its enterprise plan."}
    added = client.post(f"/api/sessions/{sid}/documents", json=doc)
    assert added.status_code == 201 and added.json()["source"]["id"] == "D1"
    assert any(h["source_id"] == "D1" for h in store.search(sid, "Zebra enterprise plan"))


def test_snippet_does_not_overwrite_scraped_page(store):
    source = {"id": "S1", "url": "https://x.example.com", "title": "x"}
    store.add("a", source, PAGE * 20 + " Enterprise costs 99 dollars.")
    store.add("a", source, "short snippet")
    assert any("Enterprise costs 99" in h["text"] for h in store.search("a", "enterprise", k=20))


def test_restart_marks_unfinished_sessions(tmp_path):
    path = str(tmp_path / "app.db")
    session_id = Database(path).create("Analyse Acme pricing")
    restarted = Database(path)
    assert restarted.mark_interrupted() == 1
    assert restarted.get(session_id)["status"] == "interrupted"


def test_structured_output_falls_back_to_second_method():
    class Flaky:
        def with_structured_output(self, schema, method):
            def invoke(_):
                if method == "function_calling":
                    raise ValueError("tool_use_failed")
                return Plan(goal="g", tasks=["t"])
            return type("R", (), {"invoke": staticmethod(invoke)})()

    assert structured(Flaky(), Plan, "s", "u").tasks == ["t"]


def test_too_many_jobs_are_rejected(tmp_path, monkeypatch):
    from agent_app import app

    db = Database(str(tmp_path / "app.db"))
    monkeypatch.setattr(api, "database", lambda: db)
    monkeypatch.setattr(api, "_running", {"a", "b"})
    sid = db.create("Analyse Acme pricing")
    assert TestClient(app).get(f"/api/sessions/{sid}/stream").status_code == 429
    assert db.get(sid)["status"] == "rejected"
