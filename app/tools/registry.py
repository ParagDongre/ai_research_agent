"""LangChain tools the LLM can choose from, bound to one research session."""
from langchain_core.tools import tool

from app.tools import web


class SourceRegistry:
    """Gives each URL a stable citation ID (S1, S2, ...)."""

    def __init__(self, sources=None):
        self.sources = list(sources or [])

    def add(self, url, title):
        for source in self.sources:
            if source["url"] == url:
                return source
        source = {"id": f"S{len(self.sources) + 1}", "url": url, "title": title or url}
        self.sources.append(source)
        return source


def build_tools(session_id, store, registry):
    @tool
    def web_search(query: str) -> str:
        """Search the public web. Use for discovering companies, facts and recent information."""
        query = query.strip()[:300]
        if not query:
            return "ERROR: empty query"
        lines = []
        for result in web.tavily_search(query):
            source = registry.add(result["url"], result["title"])
            store.add(session_id, source, result["content"])
            lines.append(f"[{source['id']}] {source['title']} - {source['url']}\n{result['content'][:350]}")
        return "\n\n".join(lines) or "No results. Try a different query."

    @tool
    def extract_page(url: str) -> str:
        """Read the full text of one web page, e.g. a pricing or product page found by web_search."""
        text = web.firecrawl_scrape(url)
        source = registry.add(url, url)
        count = store.add(session_id, source, text)
        return f"[{source['id']}] stored {count} chunks. Beginning of page:\n{text[:900]}"

    @tool
    def search_memory(query: str) -> str:
        """Semantic search over pages already collected in this research session."""
        hits = store.search(session_id, query[:300], k=4)
        return "\n\n".join(f"[{h['source_id']}] {h['text'][:500]}" for h in hits) or "Nothing stored yet."

    return [web_search, extract_page, search_memory]
