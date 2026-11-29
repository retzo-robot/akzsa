"""Times the chat models on your own Groq key, so the choice of GROQ_MODEL rests on numbers.

    cd server
    python scripts/bench_groq.py                       # compares the default pair
    python scripts/bench_groq.py openai/gpt-oss-120b qwen/qwen3.6-27b

For every model it runs the same four prompts (a short chat answer, a Hinglish answer, a reply, and the tiny
"search or not?" decision) three times and prints the median time and the first line of each answer so you can judge
the quality yourself. It only reads GROQ_API_KEY from server/.env or the environment; nothing is stored.
"""
import json
import os
import statistics
import sys
import time

import httpx
from dotenv import load_dotenv

load_dotenv()
URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
RUNS = 3

PROMPTS = {
    "chat": [{"role": "user", "content": "Explain in three short sentences why the sky is blue."}],
    "hinglish": [{"role": "user", "content": "bhai kal ka plan kya hai? office ke baad gym chalein ya movie?"}],
    "reply": [
        {"role": "system", "content": "Write a short friendly reply as the owner of the phone. Output only the reply."},
        {"role": "user", "content": "Hey, are we still meeting at 6 tomorrow near the metro?"},
    ],
    "decide": [
        {"role": "system", "content": 'Decide if answering needs a web search. Reply with only JSON: {"search": true, "query": "..."} or {"search": false, "query": ""}.'},
        {"role": "user", "content": "who is the cm of karnataka"},
    ],
}


def ask(model, key, messages):
    body = {"model": model, "messages": messages, "temperature": 0.2, "max_completion_tokens": 1500}
    if model.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"
    started = time.perf_counter()
    response = httpx.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=60)
    elapsed = time.perf_counter() - started
    if response.status_code != 200:
        return elapsed, f"HTTP {response.status_code}: {response.text[:120]}"
    text = (response.json()["choices"][0]["message"].get("content") or "").strip()
    return elapsed, text or "(empty answer)"


def main():
    key = os.getenv("GROQ_API_KEY", "").split(",")[0].strip()
    if not key:
        sys.exit("Set GROQ_API_KEY in server/.env first.")
    models = sys.argv[1:] or DEFAULT_MODELS
    print(f"{'model':28} {'prompt':9} {'median s':>9} {'slowest s':>10}  first line of the answer")
    for model in models:
        for name, messages in PROMPTS.items():
            times, sample = [], ""
            for _ in range(RUNS):
                elapsed, text = ask(model, key, messages)
                times.append(elapsed)
                sample = text
            line = sample.splitlines()[0][:70] if sample else ""
            print(f"{model:28} {name:9} {statistics.median(times):9.2f} {max(times):10.2f}  {line}")


if __name__ == "__main__":
    main()
