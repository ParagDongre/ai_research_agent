"""Run blocking work in a thread and stream its progress as Server-Sent Events."""
import json
import logging
import queue
import threading

from fastapi.responses import StreamingResponse

log = logging.getLogger("sse")
KEEP_ALIVE = ": keep-alive\n\n"


def event(payload):
    return f"data: {json.dumps(payload)}\n\n"


def stream(work, poll=15.0):
    """``work(emit)`` returns the final result. A client disconnect does not cancel it."""
    events = queue.Queue()

    def emit(stage, message, **extra):
        events.put({"type": "progress", "stage": stage, "message": message, **extra})

    def run():
        try:
            events.put({"type": "result", "data": work(emit)})
        except Exception as exc:
            log.exception("job failed")
            text = str(exc) if isinstance(exc, RuntimeError) else "Unexpected server error"
            events.put({"type": "error", "message": text[:300]})

    def generate():
        threading.Thread(target=run, daemon=True).start()
        while True:
            try:
                item = events.get(timeout=poll)
            except queue.Empty:
                yield KEEP_ALIVE
                continue
            yield event(item)
            if item["type"] in ("result", "error"):
                return

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
