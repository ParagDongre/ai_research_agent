"""Interactive local UI for the Composio buildability research agent.

Run with: uvicorn agent_app:app --reload
Keep API keys in the environment; the browser never receives them.
"""
import json
import re
import queue
import threading
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from pass1_agent import research_app

app = FastAPI(title="Buildability Research Agent")

PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Buildability Research Agent</title><style>
:root{--ink:#1b1a17;--muted:#5a574d;--line:#d8d5c9;--paper:#f3f2ec;--teal:#1f6f5e;--tealbg:#dceae5;--rust:#a6431f}*{box-sizing:border-box}body{margin:0;background:var(--paper);font:16px Inter,system-ui,sans-serif;color:var(--ink)}main{max-width:820px;margin:auto;padding:64px 24px}h1{font-size:clamp(30px,6vw,46px);letter-spacing:-.04em;margin:8px 0}.eyebrow,.status{font:12px ui-monospace,monospace;letter-spacing:.04em;text-transform:uppercase;color:var(--muted)}p{line-height:1.6;color:var(--muted);max-width:690px}.panel,.result{background:#fff;border:1px solid var(--line);border-radius:10px;padding:22px;margin-top:28px}label{font-weight:700;display:block;margin-bottom:8px}input{width:100%;padding:13px;border:1px solid var(--line);border-radius:6px;font:inherit}button{margin-top:14px;background:var(--teal);color:#fff;border:0;border-radius:6px;padding:12px 18px;font-weight:700;font-size:15px;cursor:pointer}button:disabled{opacity:.55;cursor:wait}.steps{padding:0;margin:18px 0 0;list-style:none}.steps li{border-left:2px solid var(--line);padding:6px 0 6px 14px;color:var(--muted)}.steps li.active{border-color:var(--teal);color:var(--ink)}.steps li.done{border-color:var(--teal)}.result{display:none}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:7px;overflow:hidden;margin-top:16px}.field{background:#fff;padding:13px}.field b{display:block;font:11px ui-monospace,monospace;text-transform:uppercase;color:var(--muted);margin-bottom:5px}a{color:var(--teal);word-break:break-all}.error{color:var(--rust)}</style></head><body><main><div class="eyebrow">Composio · runnable research prototype</div><h1>Buildability Research Agent</h1><p>Give the agent an app name. It finds developer docs, reads the evidence, and extracts the access and toolkit-buildability decision into a structured record. Keys are used server-side only.</p><section class="panel"><label for="app">App to research</label><input id="app" placeholder="e.g. HubSpot" autocomplete="off"><button id="go">Research app</button><ul class="steps" id="steps"><li>Waiting for a research request</li></ul></section><section class="result" id="result"><div class="status">Evidence-backed output</div><h2 id="title"></h2><div class="grid" id="grid"></div></section></main><script>
const go=document.querySelector('#go'), input=document.querySelector('#app'), steps=document.querySelector('#steps'), result=document.querySelector('#result'), grid=document.querySelector('#grid');
function escape(s){const d=document.createElement('div');d.textContent=String(s??'—');return d.innerHTML}
go.onclick=()=>{const name=input.value.trim();if(!name)return input.focus();go.disabled=true;result.style.display='none';steps.innerHTML='';const es=new EventSource('/api/research/stream?app='+encodeURIComponent(name));es.onmessage=e=>{const x=JSON.parse(e.data);if(x.type==='progress'){steps.insertAdjacentHTML('beforeend',`<li class="active">${escape(x.message)}</li>`);const a=steps.querySelectorAll('.active');if(a.length>1)a[0].classList.replace('active','done')}else if(x.type==='result'){es.close();go.disabled=false;show(x.data)}else if(x.type==='error'){es.close();go.disabled=false;steps.insertAdjacentHTML('beforeend',`<li class="error">${escape(x.message)}</li>`)}};es.onerror=()=>{if(es.readyState===EventSource.CLOSED)return;es.close();go.disabled=false;steps.insertAdjacentHTML('beforeend','<li class="error">Connection failed. Check the server and API keys.</li>')};};
function show(d){document.querySelector('#title').textContent=d.app;const keys=['one_liner','category','auth','self_serve','surface','mcp','verdict','blocker','confidence'];grid.innerHTML=keys.map(k=>`<div class="field"><b>${escape(k.replace('_',' '))}</b>${escape(d[k])}</div>`).join('')+`<div class="field"><b>Evidence</b><a href="${escape(d.evidence)}" target="_blank" rel="noreferrer">${escape(d.evidence)}</a></div>`;result.style.display='block'}
input.addEventListener('keydown',e=>{if(e.key==='Enter')go.click()});</script></body></html>'''

@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE

@app.get("/case-study")
def case_study():
    return FileResponse("index.html", media_type="text/html")

@app.get("/api/research/stream")
def stream_research(app: str = Query(..., min_length=2, max_length=100), hint_url: Optional[str] = None):
    # Plain app names only prevents accidental use as a request URL or command.
    if not re.fullmatch(r"[\w .&()+,'/-]+", app):
        raise HTTPException(status_code=400, detail="Use an app name, not a URL or special characters.")

    def event(payload):
        return f"data: {json.dumps(payload)}\n\n"

    def generate():
        events = queue.Queue()
        completed = threading.Event()
        outcome = {}
        def progress(stage, message):
            events.put({"type": "progress", "stage": stage, "message": message})
        def run_agent():
            try:
                outcome["record"] = research_app(app, hint_url, progress)
            except Exception as exc:
                outcome["error"] = str(exc)
            finally:
                completed.set()

        events.put({"type": "progress", "stage": "start", "message": f"Starting research for {app}"})
        threading.Thread(target=run_agent, daemon=True).start()
        while not completed.is_set() or not events.empty():
            try:
                yield event(events.get(timeout=0.25))
            except queue.Empty:
                # A comment is a valid SSE keep-alive and avoids proxy timeouts.
                yield ": keep-alive\\n\\n"
        if "error" in outcome:
            yield event({"type": "error", "message": f"Research failed: {outcome['error']}"})
        else:
            yield event({"type": "result", "data": outcome["record"]})

    return StreamingResponse(generate(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
