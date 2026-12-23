"""Reporting agent: the LLM writes prose; code builds tables and references."""
import re

from app.llm import compact, structured
from app.schemas import Narrative

SYSTEM = ("You write research reports. Use only the supplied findings and table. Cite sources as [S1]. "
          "Do not add new facts or numbers. State clearly when evidence is weak.")

LABELS = {"verified": "Corroborated", "source_claim": "Source claim",
          "estimate": "Estimate", "assumption": "Assumption"}


def _cell(value):
    return str(value).replace("|", "/").replace("\n", " ")


def write_report(model, objective, findings, rows, contradictions, gaps, sources):
    narrative = structured(model, Narrative, SYSTEM, compact(
        {"objective": objective, "findings": findings, "comparison": rows, "gaps": gaps}, 12000))
    known = {s["id"] for s in sources}

    def scrub(text):  # remove citations to sources that do not exist
        return re.sub(r"\[(S\d+)\]", lambda m: m.group(0) if m.group(1) in known else "", text)

    out = [f"# {scrub(narrative.title)}", "", "## Executive summary", scrub(narrative.executive_summary)]
    if rows:
        out += ["", "## Comparison", "| Name | Product | Customers | Pricing | Positioning | Sources |",
                "|---|---|---|---|---|---|"]
        out += [f"| {_cell(r['name'])} | {_cell(r['product'])} | {_cell(r['target_customers'])} | "
                f"{_cell(r['pricing'])} | {_cell(r['positioning'])} | "
                f"{' '.join(f'[{s}]' for s in r['source_ids'])} |" for r in rows]
    out += ["", "## Findings"] + [
        f"- **{LABELS[f['label']]}:** {f['claim']} {' '.join(f'[{s}]' for s in f['source_ids'])}" for f in findings]
    for heading, items in (("Strategic insights", narrative.insights),
                           ("Recommendations", narrative.recommendations),
                           ("Contradictions", contradictions), ("Gaps and limitations", gaps)):
        if items:
            out += ["", f"## {heading}"] + [f"- {scrub(str(i))}" for i in items]
    cited = set(re.findall(r"\[(S\d+)\]", "\n".join(out)))
    out += ["", "## Sources"] + [f"- [{s['id']}] {s['title']} — {s['url']}" for s in sources if s["id"] in cited]
    return "\n".join(out)
