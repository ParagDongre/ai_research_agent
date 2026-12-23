"""RAG storage: clean -> chunk -> embed -> ChromaDB -> semantic search."""
import hashlib
import re

from app.config import settings


def clean(text):
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)       # images
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)    # links -> link text
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def chunk(text, size=900, overlap=150):
    """Cut at paragraph/sentence boundaries where possible, with overlap."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n\n", start, end), text.rfind(". ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


class ResearchStore:
    """One Chroma collection; every chunk is tagged with its research session."""

    def __init__(self, path=None, embedding_function=None):
        import chromadb
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        client = chromadb.PersistentClient(path=path or f"{settings.data_dir}/chroma")
        # Default: all-MiniLM-L6-v2 via ONNX, runs locally, downloaded on first use.
        self.collection = client.get_or_create_collection(
            "research", embedding_function=embedding_function or DefaultEmbeddingFunction(),
            configuration={"hnsw": {"space": "cosine"}})

    def add(self, session_id, source, text, replace=False):
        pieces = chunk(clean(text))
        if not pieces:
            return 0
        digest = hashlib.sha1(source["url"].encode()).hexdigest()[:12]
        ids = [f"{session_id}:{digest}:{i}" for i in range(len(pieces))]
        same_url = {"$and": [{"session_id": session_id}, {"url": source["url"]}]}
        stored = self.collection.get(where=same_url, include=["documents"])["documents"]
        # A later search snippet must never overwrite a fully scraped page.
        if not replace and sum(map(len, stored)) > sum(map(len, pieces)):
            return len(stored)
        self.collection.delete(where=same_url)
        self.collection.add(ids=ids, documents=pieces, metadatas=[
            {"session_id": session_id, "source_id": source["id"], "url": source["url"],
             "title": source["title"], "chunk": i} for i in range(len(pieces))])
        return len(pieces)

    def search(self, session_id, query, k=6):
        found = self.collection.query(query_texts=[query], n_results=k,
                                      where={"session_id": session_id})
        return [{"text": doc, **meta, "distance": dist} for doc, meta, dist in
                zip(found["documents"][0], found["metadatas"][0], found["distances"][0])]
