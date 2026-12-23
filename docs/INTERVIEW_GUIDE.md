# Interview guide

Each part: what and why, how it works, choice and alternative, what can go wrong, test, questions.

## FastAPI, Pydantic, SQLite
- **What/why:** HTTP layer; Pydantic rejects bad input and bad LLM output; SQLite keeps sessions across restarts.
- **How:** `POST` creates a session, then `GET .../stream` runs it (EventSource can only send GET).
- **Alternative:** Flask; Postgres when several servers share data.
- **Risks:** one process only, because the "already running" guard is in memory.
- **Test:** `test_api_end_to_end`.
- **Ask yourself:** Why two requests to start a job? Why return 409 on a second stream?

## SSE
- **What/why:** one-way server-to-browser progress. A worker thread puts events in a queue; a generator sends them.
- **Alternative:** WebSockets (two-way, not needed); a job queue such as Celery for durable jobs.
- **Risks:** proxy timeouts (keep-alive comments), auto-reconnect starting a job twice.
- **Test:** `test_sse_keep_alive_does_not_swallow_result`.
- **Ask yourself:** What ends an SSE event? (a blank line, which is what the old bug missed)

## LangChain and tool calling
- **What/why:** common interface for chat models, tools and structured output.
- **Normal API call vs tool calling:** in a normal call your code decides what to run. In tool calling you send the model
  tool names, descriptions and argument schemas; it replies with a request such as `web_search(query=...)`; your code
  validates and executes it, returns a `ToolMessage`, and the model decides the next step. The model never runs code.
- **Where:** `app/tools/registry.py`, `app/agents/research.py`. Summarising, comparison and verification are deliberately
  not tools: they must always happen, so the graph runs them.
- **Alternative:** the Groq SDK directly, or `create_agent`. The loop is hand-written so you can explain it.
- **Risks:** wrong tool or arguments, endless loops (call budget), prompt injection from web pages (prompt warning,
  read-only tools; not a complete defence).
- **Test:** `test_full_workflow`, `test_search_failure_is_reported`.
- **Ask yourself:** How do you stop an agent looping? Why must every tool call get a reply message?

## LangGraph
- **What/why:** a workflow as a graph: nodes are functions, state is a shared dictionary, edges choose what is next.
- **How:** each node returns only the keys it changes. `after_verify` loops back, reports or fails. `MAX_RESEARCH_ROUNDS`
  guarantees termination.
- **Alternative:** plain `while`/`if` code. That is fine for linear flows; the graph makes loops and state explicit.
- **Not used:** checkpointing, so an interrupted run cannot resume. That is a good next feature.
- **Test:** `test_quality_check_loops_back_once_then_stops`.
- **Ask yourself:** What is a conditional edge? Where is state stored?

## RAG, embeddings, ChromaDB
- **What/why:** instead of sending every page to the LLM, find only the relevant pieces.
- **How:** clean -> 900-character chunks with 150 overlap -> MiniLM turns each into 384 numbers -> Chroma stores them ->
  the question is embedded too -> nearest by cosine distance -> those chunks go into the prompt.
- **Alternative:** FAISS, pgvector, Qdrant; keyword (BM25) or hybrid search.
- **Risks:** chunks split a fact; weak matching for non-English text and tables; no distance cut-off yet, so irrelevant
  chunks can be returned and the prompt must say "not in sources".
- **Test:** retrieval and chunking tests use a fake embedding; `check_setup` tests the real one.
- **Ask yourself:** How did you pick chunk size? How would you measure retrieval quality? (recall@k on labelled questions)

## Quality and verification
- **What/why:** LLMs invent things. Code checks that each finding cites a real source and its quote appears there.
  "Corroborated" needs two domains. An LLM then looks for gaps.
- **Limit:** quote presence is not logical entailment; two domains may copy each other.
- **Alternative:** a second LLM judging entailment, or an NLI model.
- **Test:** `test_invented_quote_is_rejected`, `test_grounding_needs_a_real_source`.
- **Ask yourself:** Why not let the LLM check itself?

## Reliability and security
Timeouts, backoff on 429/5xx, `Retry-After`, a tool error becomes text the model can react to, keys only in `.env`,
public-URL check, HTML escaping in the UI. Question to prepare: what would you add before going public?
(authentication, rate limiting, job queue, cost limits, monitoring)

## Mock answers: harder questions
**Why do chunks overlap?** A fact can straddle a boundary. Repeating about 150 characters keeps it whole in at least one
chunk more often. The cost is extra storage and some duplicate context.

**What if nothing stored is relevant?** Vector search still returns the nearest chunks. Here only the prompt tells the
model to say the answer is missing. A better fix is a maximum cosine distance, chosen by measuring distances on labelled
relevant and irrelevant questions, then returning "not found" without calling the LLM.

**Can a grounded claim still be wrong?** Yes. Source: "Acme does not offer a free plan". The quote "offer a free plan"
exists in it, so a claim that Acme has a free plan would pass. The source itself can also be outdated or false. Fixes:
an entailment check, several independent sources, and human review.
