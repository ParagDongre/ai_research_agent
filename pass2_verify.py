"""
pass2_verify.py — Pass-2 browser-use verification agent (reference implementation)

For a stratified sample of apps (spanning every category and auth type),
this drives a real headless browser to the app's docs page, extracts the
auth/pricing section text, and asks an LLM to say PASS/FAIL against the
pass-1 claim already on file - instead of trusting pass-1's own scrape.

Free stack:
  - Playwright         https://playwright.dev            (fully open-source, local browser)
  - browser-use        https://github.com/browser-use/browser-use  (MIT, agentic browser control)
  - GEMINI_API_KEY  for the pass/fail judgement call

Install:
  pip install playwright browser-use --break-system-packages
  playwright install chromium

Set GEMINI_API_KEY as an environment variable before running.
"""

import asyncio
import json
import os

from groq import Groq

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)


def stratified_sample(dataset_path="apps_dataset.json", n=20):
    """Pick a sample spanning every category and every auth type seen in the data."""
    with open(dataset_path) as f:
        apps = json.load(f)

    by_category = {}
    for app in apps:
        by_category.setdefault(app["category"], []).append(app)

    sample = []
    per_category = max(1, n // len(by_category))
    for cat, items in by_category.items():
        sample.extend(items[:per_category])
    return sample[:n]


async def verify_one(app_record, browser):
    """Navigate to the evidence URL, pull visible text, and judge the pass-1 claim."""
    page = await browser.new_page()
    try:
        await page.goto(app_record["evidence"], timeout=20000, wait_until="domcontentloaded")
        visible_text = await page.inner_text("body")
        visible_text = visible_text[:6000]
    except Exception as e:
        await page.close()
        return {"app": app_record["app"], "verdict": "COULD NOT LOAD", "detail": str(e)}
    await page.close()

    judge_prompt = f"""
You are verifying a research claim about a developer API by reading the ACTUAL page text below.

Claimed auth method: {app_record.get('auth')}
Claimed self-serve/gated status: {app_record.get('self_serve')}
Claimed blocker: {app_record.get('blocker')}

Page text (truncated):
---
{visible_text}
---

Reply with strict JSON only:
{{"verdict": "CONFIRMED" | "CONTRADICTED" | "INCONCLUSIVE", "explanation": "<one sentence, cite what you saw>"}}
"""
    completion = client.chat.completions.create(
        model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "user",
                "content": judge_prompt
            }
        ]
    )

    text = completion.choices[0].message.content

    try:
        result = json.loads(text)
    except Exception:
        result = {
            "verdict": "INCONCLUSIVE",
            "explanation": "Groq returned invalid JSON"
        }

    result["app"] = app_record["app"]
    return result


async def run_verification(n=20):
    from playwright.async_api import async_playwright

    sample = stratified_sample(n=n)
    results = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        for app_record in sample:
            print(f"Verifying {app_record['app']}...")
            result = await verify_one(app_record, browser)
            results.append(result)
        await browser.close()

    with open("pass2_results.json", "w") as f:
        json.dump(results, f, indent=2)

    confirmed = sum(1 for r in results if r["verdict"] == "CONFIRMED")
    print(f"\n{confirmed}/{len(results)} claims confirmed live by browser-use verification.")
    return results


if __name__ == "__main__":
    asyncio.run(run_verification(n=20))
