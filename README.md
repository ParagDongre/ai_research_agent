# AI Research & Intelligence Agent 2.0

Give it a research objective. It plans tasks, lets an LLM choose search and extraction tools, stores evidence in ChromaDB,
analyses the retrieved chunks, checks claims against sources and writes a cited report. You can then ask follow-ups (RAG).

The original buildability agent still works at `/buildability`; its case study is at `/case-study`.

## Setup (Python 3.11+)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt   # exact tested versions: add -c requirements.lock.txt
cp .env.example .env               # Windows: copy .env.example .env   (then add your keys)
pytest -q                          # offline, no keys needed
python -m scripts.check_setup      # live check of Groq, Tavily, Firecrawl, embeddings
uvicorn agent_app:app --reload     # http://127.0.0.1:8000
```

The first run downloads the all-MiniLM-L6-v2 embedding model (about 80 MB). Run one server process only.

## Keys and cost

| Service | Required | Free allowance (verify on the provider's page) |
|---|---|---|
| Groq `openai/gpt-oss-120b` | yes | 30 requests/min, 8K tokens/min, 200K tokens/day |
| Tavily | yes | about 1,000 credits/month |
| Firecrawl | optional (search snippets are used without it) | about 500 credits |
| Embeddings, ChromaDB, SQLite | no key | local, free |

Expected cost for learning use: zero. A run may use tens of thousands of tokens (an estimate, not measured), so on the
free tier expect waits of several minutes and only a handful of runs per day.

## API

| Method and path | Purpose |
|---|---|
| `GET /api/health` | Configuration check (key names only, never values) |
| `POST /api/sessions` `{objective}` | Create a research session |
| `GET /api/sessions/{id}/stream` | Run it, streaming progress (SSE) |
| `GET /api/sessions`, `GET /api/sessions/{id}` | History and saved reports |
| `POST /api/sessions/{id}/ask` `{question}` | Follow-up answered from retrieved chunks |
| `POST /api/sessions/{id}/documents` `{name, text}` | Add your own text to a session |
| `GET /api/research/stream?app=` | Original buildability agent |

Interactive docs: `/docs`.

## Sample objectives
- Analyse the Indian AI SaaS market: five emerging competitors, products, customers, pricing, positioning.
- Compare the pricing and target users of three open-source vector databases.
- What are the authentication options and free-tier limits of HubSpot's API?

## Limitations
- No user accounts or per-user rate limiting. Do not expose it publicly as is.
- A running job continues if the browser disconnects; after a server restart, unfinished sessions show as `interrupted`.
- The grounding check proves a quote exists in a cited source, not that it implies the claim.
- The report's summary and insights are LLM prose and are not checked sentence by sentence.
- Scanned PDFs and PDF upload are not supported.

See `docs/ARCHITECTURE.md` and `docs/INTERVIEW_GUIDE.md`.
