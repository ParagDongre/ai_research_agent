"""Research agent: an LLM-driven tool-calling loop."""
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from app.config import settings
from app.llm import UNTRUSTED

SYSTEM = ("You are a research agent. Collect evidence for the tasks using the tools. "
          "Search first, then read the most useful pages (pricing, product, official sites). "
          "Prefer several independent sources. Stop calling tools once you have enough, "
          "then reply with one line. " + UNTRUSTED)


def run_research(model, tools, objective, tasks, emit, max_calls=None):
    """The model picks tools and arguments; our code executes them."""
    max_calls = max_calls or settings.max_tool_calls
    by_name = {t.name: t for t in tools}
    bound = model.bind_tools(tools)
    messages = [SystemMessage(SYSTEM), HumanMessage(
        f"Objective: {objective}\nTasks:\n- " + "\n- ".join(tasks) + f"\nTool call budget: {max_calls}")]
    calls, errors = 0, []
    while calls < max_calls:
        # Keep the latest results in full; shorten older ones to stay under token limits.
        for old in [m for m in messages if isinstance(m, ToolMessage)][:-2]:
            old.content = old.content[:300]
        try:
            reply = bound.invoke(messages)
        except Exception as exc:
            errors.append(f"model error during research: {type(exc).__name__}")
            break
        messages.append(reply)
        if not reply.tool_calls:
            break
        for call in reply.tool_calls:  # every call must get a ToolMessage back
            args = call.get("args") or {}
            detail = str(args.get("query") or args.get("url") or "")[:120]
            if calls >= max_calls:
                output = "ERROR: tool budget exhausted"
            elif call["name"] not in by_name:
                output = "ERROR: unknown tool"
                calls += 1
            else:
                calls += 1
                emit("tool", f"{call['name']}: {detail}", status="running")
                try:
                    output = by_name[call["name"]].invoke(args)  # args validated by the tool schema
                    emit("tool", f"{call['name']} finished", status="ok")
                except Exception as exc:
                    output = f"ERROR: {exc}"
                    errors.append(f"{call['name']}: {str(exc)[:200]}")
                    emit("tool", f"{call['name']} failed: {str(exc)[:160]}", status="error")
            messages.append(ToolMessage(content=output, tool_call_id=call["id"]))
    return errors
