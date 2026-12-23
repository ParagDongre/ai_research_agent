"""Live check of every external integration. Run: python -m scripts.check_setup"""
import tempfile

from app.config import settings
from app.llm import get_model
from app.rag.store import ResearchStore
from app.tools import web


def embeddings():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store = ResearchStore(path=folder)
        store.add("t", {"id": "S1", "url": "https://example.com/a", "title": "a"}, "The plan costs ten dollars.")
        store.add("t", {"id": "S2", "url": "https://example.com/b", "title": "b"}, "Tigers live in forests.")
        assert store.search("t", "What is the price?", k=1)[0]["source_id"] == "S1", "wrong match"


def tool_calling():
    from langchain_core.tools import tool

    @tool
    def web_search(query: str) -> str:
        """Search the web."""
        return ""

    reply = get_model().bind_tools([web_search]).invoke("Search the web for Groq pricing.")
    assert reply.tool_calls, "model did not call the tool"


CHECKS = {"Local embeddings + ChromaDB": embeddings, "Groq tool calling": tool_calling,
          "Tavily search": lambda: web.tavily_search("python", 1),
          "Firecrawl scrape": lambda: web.firecrawl_scrape("https://example.com")}

if __name__ == "__main__":
    print("Model:", settings.model)
    failed = 0
    for name, check in CHECKS.items():
        try:
            check()
            print(f"PASS  {name}")
        except Exception as exc:
            failed += 1
            print(f"FAIL  {name}: {str(exc)[:200]}")
    raise SystemExit(1 if failed else 0)
