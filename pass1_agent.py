"""
pass1_agent.py — Pass-1 research agent (reference implementation)

Pipeline per app:
  1. Tavily search  -> "{app} API documentation authentication"
  2. Firecrawl scrape -> the top docs URL, converted to clean markdown
  3. Groq -> structured JSON extraction against a fixed schema
  4. Append to data/apps_dataset.json with a "confidence" field

All three services have free tiers (no card required):
  - Tavily:    https://tavily.com            (1,000 search credits/month)
  - Firecrawl: https://firecrawl.dev         (~500 scrape credits, free)
  - Gemini:    https://console.groq.com  (generous free RPM/RPD)

Set these as environment variables before running:
  export TAVILY_API_KEY=...
  export FIRECRAWL_API_KEY=...
  export GROQ_API_KEY=...

Optionally route the search/scrape calls through Composio's MCP/SDK instead
of calling Tavily/Firecrawl directly - swap `tavily_search` / `firecrawl_scrape`
below for `composio_client.tools.execute(...)` calls. Composio's own toolkit
already wraps a number of search/scraping connectors, which is the "use our
own SDK" spirit of the assignment.
"""

import os
import json
import time
import requests
from groq import Groq

TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
FIRECRAWL_API_KEY = os.environ.get("FIRECRAWL_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
client = None


def get_client():
    """Create the LLM client only when the agent is actually run."""
    global client
    if client is None:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set")
        client = Groq(api_key=GROQ_API_KEY)
    return client

EXTRACTION_SCHEMA_PROMPT = """
You are a research agent building an "agent toolkit buildability" dataset.
Given raw scraped text from an app's developer documentation / pricing page,
extract ONLY the following fields as strict JSON, no preamble, no markdown fences:

{
  "category": "<one of the 10 known categories, or best guess>",
  "one_liner": "<what the app does, <=15 words>",
  "auth": "<OAuth2 | API key | Basic | token | other, be specific>",
  "self_serve": "<'self-serve' if a developer can get credentials for free/trial without approval, else 'gated' with a short reason>",
  "surface": "<REST/GraphQL/etc, and how broad>",
  "mcp": "<'official <name> MCP server' | 'community MCP servers exist' | 'none found'>",
  "verdict": "<'buildable' | 'blocked'>",
  "blocker": "<'none' or the main blocker in one sentence>",
  "confidence": "<'high' if docs directly state this, 'medium' if inferred, 'low' if guessed>"
}

Raw scraped text:
---
{CONTEXT}
---
"""

def tavily_search(query, max_results=3):
    resp = requests.post(
        "https://api.tavily.com/search",
        json={"api_key": TAVILY_API_KEY, "query": query, "max_results": max_results},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("results", [])


def firecrawl_scrape(url):
    resp = requests.post(
        "https://api.firecrawl.dev/v1/scrape",
        headers={"Authorization": f"Bearer {FIRECRAWL_API_KEY}"},
        json={"url": url, "formats": ["markdown"]},
        timeout=45,
    )
    resp.raise_for_status()
    data = resp.json()
    return data.get("data", {}).get("markdown", "")[:8000]  # cap context size


def llm_extract(app_name, context_text):
    prompt = EXTRACTION_SCHEMA_PROMPT.replace(
        "{CONTEXT}",
        context_text or "(no scraped text)"
    )

    completion = get_client().chat.completions.create(
        model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
        messages=[
            {
                "role": "user",
                "content": f"App: {app_name}\n\n{prompt}"
            }
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    return json.loads(completion.choices[0].message.content)


def research_app(app_name, hint_url=None, on_progress=None):
    """Run the full pass-1 loop for a single app.

    ``on_progress`` is optional so the same research core can be used by a
    command-line batch job or an interactive web agent.
    """
    def report(stage, message):
        if on_progress:
            on_progress(stage, message)

    query = f"{app_name} API documentation authentication developer"
    report("search", f"Finding official developer documentation for {app_name}")
    try:
        results = tavily_search(query)
        top_url = hint_url or (results[0]["url"] if results else None)
    except Exception as e:
        print(f"  [search failed for {app_name}: {e}]")
        top_url = hint_url

    context = ""
    if top_url:
        report("scrape", f"Reading evidence at {top_url}")
        try:
            context = firecrawl_scrape(top_url)
        except Exception as e:
            print(f"  [scrape failed for {app_name}: {e}]")

    try:
        report("extract", "Extracting auth, access, API surface, MCP and buildability")
        record = llm_extract(app_name, context)
        record["app"] = app_name
        record["evidence"] = top_url or "not found"
        report("complete", "Research complete")
        return record
    except Exception as e:
        print(f"  [extraction failed for {app_name}: {e}]")
        report("failed", "The extraction step failed; this row needs manual research")
        return {"app": app_name, "confidence": "low", "blocker": "pass-1 pipeline failed - needs manual research"}


if __name__ == "__main__":
    # Example: rerun pass-1 for a handful of apps and diff against the shipped dataset
    apps_to_check = ["Pylon", "Podio", "Ahrefs"]
    results = []
    for app in apps_to_check:
        print(f"Researching {app}...")
        results.append(research_app(app))
        time.sleep(1)  # be polite to free-tier rate limits
    print(json.dumps(results, indent=2))
