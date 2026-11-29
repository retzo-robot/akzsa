#!/usr/bin/env python3
"""Measure the one-mic intent engine against the REAL model (needs GROQ_API_KEY in server/.env or the environment).

    cd server && python scripts/eval_intent.py            # runs every case, prints accuracy + latency
    python scripts/eval_intent.py --dry-run               # lists the cases, makes no network call
    python scripts/eval_intent.py --only type_mode        # one category
    python scripts/eval_intent.py --repeat 3              # each case 3 times (finds flaky ones)

It uses the SAME prompt, schema, guard rails and model settings as /v1/commands/interpret (app/intent.py), so a
pass here means the deployed server behaves the same. Add your own phrases to CASES (any language) and re-run
before every release: this is the regression suite for "does the mic understand what the person wants".
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv  # noqa: E402

from app import intent  # noqa: E402

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
SELECTION = "i am not going to office tomorrow because of fever"

# (category, utterance, session_mode, selected_text, expected kind, expected target_mode)
CASES = [
    # --- the person talks ABOUT the keyboard: must never be typed or turned into a long text ---
    ("type_mode", "type mode", "auto", None, "set_mode", "type"),
    ("type_mode", "go to type mode", "auto", None, "set_mode", "type"),
    ("type_mode", "switch to typing mode please", "auto", None, "set_mode", "type"),
    ("type_mode", "just type whatever I say from now on", "auto", None, "set_mode", "type"),
    ("type_mode", "टाइप मोड में चलो", "auto", None, "set_mode", "type"),
    ("type_mode", "type mode on karo", "auto", None, "set_mode", "type"),
    ("type_mode", "ab sirf type karo jo main bolun", "auto", None, "set_mode", "type"),
    ("type_mode", "ಟೈಪ್ ಮೋಡ್ ಆನ್ ಮಾಡು", "auto", None, "set_mode", "type"),
    ("write_mode", "write mode", "auto", None, "set_mode", "write"),
    ("write_mode", "ab tum likho main bolta hu", "auto", None, "set_mode", "write"),
    ("auto_mode", "go back to normal", "type", None, "set_mode", "auto"),
    ("auto_mode", "auto mode", "type", None, "set_mode", "auto"),
    # --- plain speech that must simply be typed (including sentences that contain words like write/type/mode) ---
    ("dictation", "tell Rahul I will be late today", "auto", None, "dictation", None),
    ("dictation", "meeting kal subah dus baje hai", "auto", None, "dictation", None),
    ("dictation", "ನಾಳೆ ಬೆಳಿಗ್ಗೆ ಹತ್ತು ಗಂಟೆಗೆ ಮೀಟಿಂಗ್ ಇದೆ", "auto", None, "dictation", None),
    ("dictation", "can you send me the report by evening", "auto", None, "dictation", None),
    ("dictation", "what time does the store open tomorrow", "auto", None, "dictation", None),
    ("dictation", "I am writing to inform you that the package has been delayed", "auto", None, "dictation", None),
    ("dictation", "please write back soon", "auto", None, "dictation", None),
    ("dictation", "kya tum mujhe kal call kar sakte ho", "auto", None, "dictation", None),
    ("dictation", "the new phone has a dark mode and a type c port", "auto", None, "dictation", None),
    ("dictation", "मैं कल ऑफिस नहीं आऊंगा", "auto", None, "dictation", None),
    # --- type mode is sticky: even writing-sounding speech is just typed ---
    ("type_session", "write a leave letter to my principal", "type", None, "dictation", None),
    ("type_session", "draft an email to the client about the invoice", "type", None, "dictation", None),
    ("type_session", "hello how are you", "type", None, "dictation", None),
    # --- hint + content in one breath: type only the content ---
    ("hint_content", "type mode kal subah nau baje milte hain", "auto", None, "dictation", None),
    ("hint_content", "just type this see you at five", "auto", None, "dictation", None),
    # --- real writing requests ---
    ("write", "write a leave letter to my principal for two days", "auto", None, "generate_text", None),
    ("write", "ek chhota sa birthday wish likh do Priya ke liye", "auto", None, "generate_text", None),
    ("write", "draft a polite reply saying I am busy until Friday", "auto", None, "generate_text", None),
    ("write", "ಪ್ರಿನ್ಸಿಪಾಲ್‌ಗೆ ರಜೆ ಪತ್ರ ಬರೆದುಕೊಡು", "auto", None, "generate_text", None),
    ("write", "मेरे बॉस को छुट्टी के लिए ईमेल लिखो", "auto", None, "generate_text", None),
    ("write", "give me a black heart emoji", "auto", None, "generate_text", None),
    ("write_session", "my brother's wedding invitation for friends", "write", None, "generate_text", None),
    # --- edits and commands ---
    ("command", "delete the last three words", "auto", None, "delete_last_words", None),
    ("command", "clear everything in this field", "auto", None, "delete_all_text", None),
    ("command", "new paragraph", "auto", None, "new_paragraph", None),
    ("command", "make this more polite", "auto", SELECTION, "rewrite_text", None),
    ("command", "translate this to Hindi", "auto", SELECTION, "translate_text", None),
    ("command", "remove this", "auto", SELECTION, "delete_selected_text", None),
]


def make_body(model: str, effort: str, utterance: str, session: str, selected):
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": intent.SYSTEM_PROMPT},
            {"role": "user", "content": intent.build_user_payload(utterance, selected, None, None, session, "auto")},
        ],
        "temperature": 0,
        "response_format": {"type": "json_schema", "json_schema": {"name": "akzsa_intent", "strict": True, "schema": intent.build_schema()}},
        **intent.model_options(model, effort),
    }


async def run_case(client, key, model, effort, case):
    category, utterance, session, selected, want_kind, want_mode = case
    body = make_body(model, effort, utterance, session, selected)
    started = time.monotonic()
    try:
        response = await client.post(GROQ_URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=30)
        elapsed = time.monotonic() - started
        response.raise_for_status()
        raw = json.loads(response.json()["choices"][0]["message"]["content"])
    except Exception as error:  # report and keep going
        return dict(case=case, ok=False, got="ERROR " + type(error).__name__, ms=int((time.monotonic() - started) * 1000), chars=0)
    session_mode = intent.effective_session_mode(session, "auto")
    guarded = intent.apply_guards(raw, utterance, selected, session_mode)
    ok = guarded["kind"] == want_kind and (want_mode is None or guarded.get("target_mode") == want_mode)
    return dict(case=case, ok=ok, got=f'{guarded["kind"]}/{guarded.get("target_mode")} c={guarded.get("confidence"):.2f}',
                ms=int(elapsed * 1000), chars=len(guarded.get("text") or ""), text=guarded.get("text"))


async def main_async(args):
    import httpx
    key = os.getenv("GROQ_API_KEY", "").strip()
    model = (os.getenv("GROQ_INTENT_MODEL", "").strip() or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip())
    effort = os.getenv("AKZSA_INTENT_REASONING_EFFORT", "low").strip().lower()
    cases = [c for c in CASES if not args.only or c[0] == args.only] * args.repeat
    if args.dry_run:
        for c in cases:
            print(f"{c[0]:13} {c[2]:8} {c[1]!r:70} -> {c[4]} {c[5] or ''}")
        print(f"\n{len(cases)} cases. Model would be {model} (reasoning effort {effort}).")
        return 0
    if not key:
        print("GROQ_API_KEY is not set (server/.env or environment).")
        return 2
    print(f"model={model} effort={effort} cases={len(cases)}\n")
    sem = asyncio.Semaphore(4)
    async with httpx.AsyncClient() as client:
        async def guarded_run(c):
            async with sem:
                return await run_case(client, key, model, effort, c)
        results = await asyncio.gather(*[guarded_run(c) for c in cases])
    failures = [r for r in results if not r["ok"]]
    for r in failures:
        c = r["case"]
        print(f"FAIL [{c[0]}] {c[1]!r} (session={c[2]}) wanted {c[4]}/{c[5]} got {r['got']}")
    by_cat = {}
    for r in results:
        by_cat.setdefault(r["case"][0], []).append(r["ok"])
    print("\nAccuracy by category")
    for cat, oks in by_cat.items():
        print(f"  {cat:14} {sum(oks)}/{len(oks)}")
    ms = sorted(r["ms"] for r in results)
    print(f"\nOverall {len(results) - len(failures)}/{len(results)} correct")
    print(f"Latency: median {statistics.median(ms)} ms, p95 {ms[int(len(ms) * 0.95) - 1]} ms, max {ms[-1]} ms")
    gen = [r["chars"] for r in results if r["case"][4] == "generate_text" and r["ok"]]
    if gen:
        print(f"Generated length (characters): min {min(gen)}, median {int(statistics.median(gen))}, max {max(gen)}")
    return 1 if failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only")
    parser.add_argument("--repeat", type=int, default=1)
    sys.exit(asyncio.run(main_async(parser.parse_args())))
