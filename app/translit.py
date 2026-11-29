"""Phonetic typing helpers (pure Python, no network): Roman letters -> native script through Sarvam's transliterate API.

The keyboard sends the Roman word the person just typed ("namaste") and gets the native-script word back
("नमस्ते"). Sarvam does the transliteration for every language, so the server needs no rule table per language.
Docs: https://docs.sarvam.ai/api-reference/text/transliterate-text  (POST https://api.sarvam.ai/transliterate,
header api-subscription-key, JSON body, input is limited to 1000 characters).
"""
from __future__ import annotations

import re
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, Optional, Tuple

SARVAM_TRANSLIT_URL = "https://api.sarvam.ai/transliterate"
MAX_INPUT = 1000          # Sarvam's own limit for one request
MAX_WORD = 64             # one keystroke-driven request is a word, never a paragraph (checked by the route for typing)

# AKZSA language code -> Sarvam BCP-47 code. Urdu and Arabic are not offered by the transliterate API.
TARGETS: Dict[str, str] = {
    "hi": "hi-IN", "mr": "mr-IN", "bn": "bn-IN", "gu": "gu-IN", "kn": "kn-IN",
    "ml": "ml-IN", "od": "od-IN", "pa": "pa-IN", "ta": "ta-IN", "te": "te-IN",
}
_ALIASES = {
    "or": "od", "hindi": "hi", "marathi": "mr", "bengali": "bn", "gujarati": "gu", "kannada": "kn",
    "malayalam": "ml", "odia": "od", "oriya": "od", "punjabi": "pa", "tamil": "ta", "telugu": "te",
}
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HAS_LATIN = re.compile(r"[A-Za-z]")


def normalise_target(raw: Optional[str]) -> Optional[str]:
    """'hi' / 'hi-IN' / 'Kannada' / 'kn_in' -> 'hi' / 'hi' / 'kn' / 'kn'. None when the language cannot be typed phonetically."""
    value = (raw or "").strip().lower().replace("_", "-")
    value = _ALIASES.get(value, value)
    base = value.split("-", 1)[0]
    base = _ALIASES.get(base, base)
    if base in TARGETS and (value == base or value.endswith("-in")):
        return base
    return None


def clean_input(raw: Optional[str], limit: int = MAX_INPUT) -> str:
    """Strips control characters and trims. Returns '' when there is nothing worth sending (no Latin letter)."""
    text = _CONTROL.sub(" ", raw or "").strip()[:limit]
    return text if _HAS_LATIN.search(text) else ""


def build_payload(text: str, target: str) -> Dict[str, Any]:
    """JSON body for Sarvam. Roman letters are 'English' input (en-IN), which Sarvam reads phonetically."""
    return {
        "input": text,
        "source_language_code": "en-IN",
        "target_language_code": TARGETS[target],
        "numerals_format": "international",
    }


def parse_response(payload: Any) -> str:
    value = payload.get("transliterated_text") if isinstance(payload, dict) else None
    return value.strip() if isinstance(value, str) else ""


class WordCache:
    """Small LRU + TTL cache so a word typed twice costs one provider call. Keys are (language, lower-cased word)."""

    def __init__(self, ttl_s: float = 6 * 3600.0, max_entries: int = 4000, clock: Callable[[], float] = time.monotonic):
        self.ttl_s, self.max_entries, self._clock = ttl_s, max_entries, clock
        self._items: "OrderedDict[Tuple[str, str], Tuple[float, str]]" = OrderedDict()

    @staticmethod
    def key(language: str, text: str) -> Tuple[str, str]:
        return (language, text.lower())

    def get(self, key: Tuple[str, str]) -> Optional[str]:
        hit = self._items.get(key)
        if hit is None:
            return None
        if hit[0] <= self._clock():
            del self._items[key]
            return None
        self._items.move_to_end(key)
        return hit[1]

    def put(self, key: Tuple[str, str], value: str) -> None:
        self._items[key] = (self._clock() + self.ttl_s, value)
        self._items.move_to_end(key)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()
