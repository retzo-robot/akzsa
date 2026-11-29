import os
import sys
from pathlib import Path

os.environ.setdefault("AKZSA_ENV", "development")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest


@pytest.fixture(autouse=True)
def _reset_abuse_controls():
    import app.main as main
    main.COMMAND_LIMITER.reset()
    main.VOICE_LIMITER.reset()
    main.GIF_LIMITER.reset()
    main.TRANSLIT_LIMITER.reset()
    main.TRANSLIT_CACHE.clear()
    main.SARVAM_API_KEY = ""      # tests opt in to Sarvam explicitly
    main.ASR_PROVIDER = "auto"
    main.TRANSLATE_PROVIDER = "auto"
    main.LIVE_DICTATION_ENABLED = True
    main.GIF_CACHE.clear()
    main.SEARCH_LIMITER.reset()
    main.SEARCH_DAILY.reset()
    main.SEARCH_DAILY_IP.reset()
    main.SEARCH_CACHE.clear()
    main.SEARCH_CREDITS.reset()
    main.TAVILY_API_KEY = ""      # tests opt in to web search explicitly
    main.GROQ_API_KEY = ""        # tests opt in to Groq explicitly (a leaked key made later tests call the fake network)
    # Several test modules share a class-level fake HTTP client; never let one test's leftovers reach the next.
    for module in list(sys.modules.values()):
        fake = getattr(module, "FakeAsyncClient", None)
        if fake is not None and hasattr(fake, "responses"):
            fake.responses, fake.calls = [], []
    yield
