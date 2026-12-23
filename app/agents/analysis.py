"""Analysis agent: reasons only over retrieved evidence."""
from app.llm import UNTRUSTED, structured
from app.schemas import Analysis

SYSTEM = ("You are an analyst. Use ONLY the evidence given. Every finding needs source_ids and a short "
          "quote copied exactly from one of those sources. Label: verified (2+ independent sources), "
          "source_claim (one source says so), estimate (a figure or projection), assumption (your own "
          "inference). Write 'not found' for unknown table cells; never guess prices. " + UNTRUSTED)


def gather_evidence(store, session_id, queries, per_query=4, limit=12):
    """RAG retrieval: the most relevant chunks for each task, without duplicates."""
    seen, hits = set(), []
    batches = [store.search(session_id, q, k=per_query) for q in queries]
    for rank in range(per_query):  # round-robin so every task is represented
        for batch in batches:
            if rank < len(batch) and batch[rank]["text"] not in seen:
                seen.add(batch[rank]["text"])
                hits.append(batch[rank])
    return hits[:limit]


def format_evidence(hits, per_chunk=900):
    body = "\n\n".join(f"[{h['source_id']}] ({h['url']})\n{h['text'][:per_chunk]}" for h in hits)
    return f"<sources>\n{body}\n</sources>"


def run_analysis(model, objective, tasks, evidence):
    return structured(model, Analysis, SYSTEM,
                      f"Objective: {objective}\nTasks: {tasks}\n\n{format_evidence(evidence)}")
