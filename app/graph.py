"""LangGraph orchestrator.

plan -> research -> analyze -> verify -> (research again | report) -> END
                     research with no evidence -> fail -> END
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents import analysis as analyst
from app.agents import quality, reporting
from app.agents.research import run_research
from app.config import settings
from app.llm import structured
from app.schemas import Plan
from app.tools.registry import SourceRegistry, build_tools

PLAN_SYSTEM = "You plan research. Break the objective into 2-5 specific, searchable tasks."


class State(TypedDict, total=False):
    session_id: str
    objective: str
    tasks: list
    queries: list          # follow-up queries requested by the quality check
    rounds: int
    errors: list
    evidence: list
    findings: list
    unsupported: list
    rows: list
    contradictions: list
    gaps: list
    report: str
    status: str


def build_graph(model, store, registry: SourceRegistry, emit=lambda *a, **k: None, max_rounds=None):
    max_rounds = max_rounds or settings.max_rounds

    def plan(state):
        emit("plan", "Planning research tasks")
        result = structured(model, Plan, PLAN_SYSTEM, state["objective"])
        emit("plan", "; ".join(result.tasks[:5]))
        return {"tasks": result.tasks[:5], 
                "rounds": 0, "errors": [], "queries": []}

    def research(state):
        emit("research", f"Research round {state['rounds'] + 1}")
        tools = build_tools(state["session_id"], store, registry)
        tasks = state["queries"] or state["tasks"]
        errors = run_research(model, tools, state["objective"], tasks, emit)
        if not registry.sources:  # the model called no working tool: search directly once
            for task in tasks[:3]:
                try:
                    tools[0].invoke({"query": task})
                except Exception as exc:
                    errors.append(f"web_search: {str(exc)[:200]}")
        return {"rounds": state["rounds"] + 1, "errors": state["errors"] + errors}

    def analyze(state):
        emit("analyze", "Retrieving relevant chunks and analysing")
        evidence = analyst.gather_evidence(store, state["session_id"], state["tasks"] + state["queries"])
        if not evidence:
            return {"evidence": [], "findings": [], "rows": [], "unsupported": [],
                    "gaps": [], "contradictions": []}
        result = analyst.run_analysis(model, state["objective"], state["tasks"], evidence)
        supported, unsupported, rows = quality.check_grounding(result, evidence)
        return {"evidence": evidence, "findings": supported, "unsupported": unsupported,
                "rows": rows, "gaps": result.gaps, "contradictions": result.contradictions}

    def verify(state):
        dropped = len(state["unsupported"])
        emit("verify", f"{len(state['findings'])} findings grounded, {dropped} dropped")
        if state["rounds"] >= max_rounds:
            return {"queries": []}
        try:
            result = quality.review(model, state["objective"], state["findings"],
                                    state["gaps"], state["contradictions"])
        except RuntimeError as exc:
            return {"queries": [], "errors": state["errors"] + [str(exc)[:200]]}
        if result.sufficient and state["findings"]:
            return {"queries": []}
        emit("verify", "Quality check requested more research")
        return {"queries": (result.follow_up_queries or result.missing or state["tasks"])[:3],
                "gaps": state["gaps"] + result.missing}

    def report(state):
        emit("report", "Writing the report")
        gaps = list(dict.fromkeys(state["gaps"]))
        if state["unsupported"]:
            gaps.append(f"{len(state['unsupported'])} unsupported claim(s) were removed by verification.")
        text = reporting.write_report(model, state["objective"], state["findings"], state["rows"],
                                      state["contradictions"], gaps, registry.sources)
        return {"report": text, "status": "completed"}

    def fail(state):
        reasons = "\n".join(f"- {e}" for e in dict.fromkeys(state.get("errors", []))) or "- no usable results"
        return {"status": "failed", "report":
                f"# Research incomplete\n\nNo grounded findings could be produced.\n\n{reasons}"}

    def after_verify(state):
        if state["queries"]:
            return "research"
        return "report" if state["findings"] else "fail"

    graph = StateGraph(State)
    for name, node in (("plan", plan), ("research", research), ("analyze", analyze),
                       ("verify", verify), ("report", report), ("fail", fail)):
        graph.add_node(name, node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "research")
    graph.add_edge("research", "analyze")
    graph.add_edge("analyze", "verify")
    graph.add_conditional_edges("verify", after_verify, ["research", "report", "fail"])
    graph.add_edge("report", END)
    graph.add_edge("fail", END)
    return graph.compile()
