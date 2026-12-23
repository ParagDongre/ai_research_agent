"""The Streamlit UI, driven headlessly with a fake LLM, search and embedder."""
from streamlit.testing.v1 import AppTest
from test_app import PAGE, BagOfWords, FakeModel

from app import api
from app.db import Database
from app.rag.store import ResearchStore
from app.tools import web


def test_streamlit_research_and_follow_up(tmp_path, monkeypatch):
    db = Database(str(tmp_path / "app.db"))
    store = ResearchStore(path=str(tmp_path / "chroma"), embedding_function=BagOfWords())
    monkeypatch.setattr(api, "database", lambda: db)
    monkeypatch.setattr(api, "store", lambda: store)
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    monkeypatch.setattr(api.settings, "groq_api_key", "test")
    monkeypatch.setattr(api.settings, "tavily_api_key", "test")
    monkeypatch.setattr(web, "tavily_search",
                        lambda q, n=5: [{"url": "https://acme.example.com", "title": "Acme", "content": PAGE}])

    at = AppTest.from_file("../streamlit_app.py", default_timeout=30).run()
    at.text_area[0].input("short")
    at.button[0].click().run()
    assert any("objective" in e.value for e in at.error)

    at.text_area[0].input("Analyse Acme pricing")
    at.button[0].click().run()
    assert not at.exception and db.list()[0]["status"] == "completed"
    assert any("Executive summary" in m.value for m in at.markdown)

    at.text_input[0].input("What is the price?")
    next(b for b in at.button if b.label == "Ask").click().run()
    assert not at.exception and any("Answer [S1]" in m.value for m in at.markdown)
