# Architecture

## Audit of version 1
- `pass1_agent.py`: fixed pipeline (Tavily -> Firecrawl -> one Groq JSON call). No tool calling, state or memory.
- `agent_app.py`: FastAPI, inline UI, SSE progress.
- `pass2_verify.py`: offline batch checker using Playwright (not in requirements). Its committed results are mostly
  INCONCLUSIVE; the README's accuracy figures come from a separate manual check in `verify_log.json`.
- `index.html`, `apps_dataset.json`: static 100-app case study.

Problems found: the model used had been shut down by Groq; the SSE keep-alive sent literal `\n` characters and could
swallow the next event (including the result); raw exception text was sent to the browser (now only expected
errors are shown); no tests or validation of LLM output.

## Version 2
```
Browser (static/app.html)
   | REST + SSE
FastAPI (app/api.py, app/sse.py) ---- SQLite (sessions, reports)
   |
LangGraph (app/graph.py)
   plan -> research -> analyze -> verify -+-> report -> end
              ^                           +-> fail -> end
              +------- gaps found --------+
   |            |           |
 research     analysis    quality / reporting        (app/agents)
   |            |
 tools ----> ChromaDB (app/rag/store.py, app/tools)
 Tavily, Firecrawl
```

```
agent_app.py        entry point + original route      app/agents/   research, analysis, quality, reporting
app/config.py       environment settings              app/tools/    web clients, LangChain tools
app/llm.py          the only provider-specific code   app/rag/      chunking and vector store
app/schemas.py      Pydantic contracts                tests/        offline tests
app/graph.py        workflow                          scripts/      live setup check
```

## Honest description of "multi-agent"
Only the research agent is agentic: the model decides which tool to call and when to stop. Analysis, review and reporting
are specialised LLM steps with their own prompts and schemas. Routing after verification depends on the state.
