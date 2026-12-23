"""Quality layer: deterministic grounding checks first, then an LLM review."""
import re
from urllib.parse import urlparse

from app.llm import compact, structured
from app.schemas import Review

SYSTEM = ("You are a strict reviewer. Decide whether the findings answer the objective. "
          "List what is missing or contradictory and suggest web queries that would fix it.")


def _norm(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def check_grounding(analysis, evidence):
    """Code, not the LLM, decides what counts as supported.

    A finding is kept only if it cites a known source AND its quote really occurs there.
    'verified' additionally needs two different domains. This proves the quote exists,
    not that it logically implies the claim.
    """
    text_by_id, domain_by_id = {}, {}
    for hit in evidence:
        text_by_id[hit["source_id"]] = text_by_id.get(hit["source_id"], "") + " " + _norm(hit["text"])
        domain_by_id[hit["source_id"]] = urlparse(hit["url"]).netloc.removeprefix("www.")

    supported, unsupported = [], []
    for finding in analysis.findings:
        item = finding.model_dump()
        item["source_ids"] = [s for s in item["source_ids"] if s in text_by_id]
        quote = _norm(item["quote"])
        if len(quote) < 12 or not any(quote in text_by_id[s] for s in item["source_ids"]):
            unsupported.append(item)
            continue
        if item["label"] == "verified" and len({domain_by_id[s] for s in item["source_ids"]}) < 2:
            item["label"] = "source_claim"
        supported.append(item)

    rows = []
    for row in analysis.comparison:
        item = row.model_dump()
        item["source_ids"] = [s for s in item["source_ids"] if s in text_by_id]
        if item["source_ids"]:
            rows.append(item)
    return supported, unsupported, rows


def review(model, objective, supported, gaps, contradictions):
    return structured(model, Review, SYSTEM, compact(
        {"objective": objective, "findings": [f["claim"] for f in supported],
         "gaps": gaps, "contradictions": contradictions}, 6000))
