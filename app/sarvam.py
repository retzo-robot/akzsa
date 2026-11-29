"""Sarvam AI speech-to-text helpers (pure Python, no network).

Indian-language dictation (Hindi, Hinglish, Kannada, Tamil, ...) is sent to Sarvam's Saaras model; English stays on
Groq Whisper unless AKZSA_ASR_PROVIDER says otherwise. The Sarvam key (SARVAM_API_KEY) exists only on the server.
Docs: https://docs.sarvam.ai/api-reference-docs/speech-to-text/transcribe  (POST https://api.sarvam.ai/speech-to-text,
header api-subscription-key, multipart form, sync limit 30 seconds of audio).
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_STT_WS_URL = "wss://api.sarvam.ai/speech-to-text/ws"
SARVAM_TRANSLATE_URL = "https://api.sarvam.ai/translate"
DEFAULT_MODEL = "saaras:v4"
SYNC_LIMIT_SECONDS = 30

# AKZSA language code -> Sarvam BCP-47 code. "hinglish" is Hindi speech written in Roman letters.
SARVAM_CODES: Dict[str, str] = {
    "hi": "hi-IN", "hinglish": "hi-IN", "bn": "bn-IN", "kn": "kn-IN", "ml": "ml-IN", "mr": "mr-IN", "od": "od-IN",
    "pa": "pa-IN", "ta": "ta-IN", "te": "te-IN", "gu": "gu-IN", "as": "as-IN", "ur": "ur-IN", "ne": "ne-IN",
    "kok": "kok-IN", "ks": "ks-IN", "sd": "sd-IN", "sa": "sa-IN", "sat": "sat-IN", "mni": "mni-IN",
    "brx": "brx-IN", "mai": "mai-IN", "doi": "doi-IN", "en": "en-IN",
}

_ALIASES = {"hinglish-latn": "hinglish", "hi-latn": "hinglish", "auto": "hinglish", "kn-in-kannada": "kn", "or": "od", "or-in": "od"}

# Languages Whisper (the Groq fallback) understands as a language hint; for anything else the hint is left out.
WHISPER_LANGUAGES = {"en", "hi", "bn", "kn", "ml", "mr", "pa", "ta", "te", "gu", "as", "ur", "ne", "sa"}


def normalise_language(raw: str) -> Optional[str]:
    """'ta-IN' / 'ta_in' / 'Hinglish' -> 'ta' / 'ta' / 'hinglish'. None when the language is not supported."""
    value = (raw or "en").strip().lower().replace("_", "-")
    value = _ALIASES.get(value, value)
    if value in SARVAM_CODES:
        return value
    base = value.split("-", 1)[0]
    if base == "en":
        return "en"               # en-US, en-GB, en-IN ...
    if base in SARVAM_CODES and (value.endswith("-in") or base == value):
        return base
    return None


def provider_order(language: str, sarvam_ready: bool, groq_ready: bool, preference: str = "auto") -> List[str]:
    """Which speech providers to try, in order (the second one is the fallback).

    auto (default): Sarvam first for Indian languages and Hinglish, Groq first for English.
    sarvam: Sarvam first for everything. groq: Groq only (Sarvam switched off)."""
    pref = (preference or "auto").strip().lower()
    if pref not in {"auto", "sarvam", "groq"}:
        pref = "auto"
    if pref == "groq":
        return ["groq"] if groq_ready else []
    order = ["sarvam", "groq"] if (pref == "sarvam" or language != "en") else ["groq", "sarvam"]
    ready = {"sarvam": sarvam_ready, "groq": groq_ready}
    return [name for name in order if ready[name]]


def form_fields(language: str, model: str = DEFAULT_MODEL, hinglish_mode: str = "translit", keyterms: Optional[List[str]] = None) -> Dict[str, str]:
    """Multipart form fields (besides the file). Hinglish asks Saaras for Roman-letter output (mode=translit)."""
    fields: Dict[str, str] = {"model": model, "language_code": SARVAM_CODES.get(language, "unknown")}
    if language == "hinglish":
        fields["mode"] = hinglish_mode if hinglish_mode in {"translit", "codemix", "transcribe", "verbatim"} else "translit"
    else:
        fields["mode"] = "transcribe"
    terms = [t.strip()[:64] for t in (keyterms or []) if t and t.strip()][:50]
    if terms and model.startswith("saaras:v4"):
        fields["keyterms"] = json.dumps(terms, ensure_ascii=False)
    return fields


def parse_transcript(payload: Any) -> str:
    text = payload.get("transcript") if isinstance(payload, dict) else None
    return text.strip() if isinstance(text, str) else ""


def extract_keyterms(vocabulary: str) -> List[str]:
    """The app's personal vocabulary (comma/newline separated words) -> Sarvam keyterms (names, brands, places)."""
    out: List[str] = []
    for part in (vocabulary or "").replace("\n", ",").split(","):
        part = part.strip()
        if 2 <= len(part) <= 64 and part.lower() not in {t.lower() for t in out}:
            out.append(part)
    return out[:50]


# ---------------------------------------------------------------------------------------------------------------
# Live dictation: Sarvam's streaming speech-to-text WebSocket (the server relays it; the app never holds the key)
# Docs: https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/streaming-api
# ---------------------------------------------------------------------------------------------------------------

STREAM_SAMPLE_RATE = 16_000


def stream_url(language: str, model: str = DEFAULT_MODEL, hinglish_mode: str = "translit", keyterms: Optional[List[str]] = None) -> str:
    """Handshake URL for the streaming endpoint. Same language/mode rules as the one-shot call; VAD signals and the
    manual flush signal are switched on so the relay can end a phrase when the speaker stops."""
    fields = form_fields(language, model, hinglish_mode, keyterms)
    query: Dict[str, str] = {
        "language-code": fields["language_code"],
        "model": fields["model"],
        "mode": fields["mode"],
        "sample_rate": str(STREAM_SAMPLE_RATE),
        "high_vad_sensitivity": "true",
        "vad_signals": "true",
        "flush_signal": "true",
    }
    if "keyterms" in fields:
        query["keyterms"] = fields["keyterms"]
    return SARVAM_STT_WS_URL + "?" + urlencode(query)


def stream_audio_message(wav_bytes_b64: str) -> str:
    """One audio message for the streaming socket (Sarvam documents base64 WAV with encoding audio/wav)."""
    return json.dumps({"audio": {"data": wav_bytes_b64, "sample_rate": STREAM_SAMPLE_RATE, "encoding": "audio/wav"}})


STREAM_FLUSH_MESSAGE = json.dumps({"type": "flush"})


def parse_stream_message(raw: Any) -> Dict[str, Any]:
    """Sarvam socket message -> {'kind': 'transcript'|'speech'|'error'|'other', ...}. Never raises on junk."""
    try:
        message = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
    except (ValueError, TypeError):
        return {"kind": "other"}
    if not isinstance(message, dict):
        return {"kind": "other"}
    kind, data = message.get("type"), message.get("data")
    data = data if isinstance(data, dict) else {}
    if kind == "data":
        text = data.get("transcript")
        return {"kind": "transcript", "text": text.strip() if isinstance(text, str) else ""}
    if kind == "events":
        signal = str(data.get("signal_type") or "").upper()
        if signal in {"START_SPEECH", "END_SPEECH"}:
            return {"kind": "speech", "state": "start" if signal == "START_SPEECH" else "end"}
        return {"kind": "other"}
    if kind == "error":
        return {"kind": "error", "code": str(data.get("code") or ""), "message": str(data.get("error") or "")[:200]}
    return {"kind": "other"}


# ---------------------------------------------------------------------------------------------------------------
# Translation (AI Workspace > Translate): Sarvam Mayura / Sarvam-Translate instead of a general chat model
# Docs: https://docs.sarvam.ai/api-reference/text/translate-text  (POST https://api.sarvam.ai/translate)
# ---------------------------------------------------------------------------------------------------------------

TRANSLATE_MODEL_MAYURA = "mayura:v1"            # 11 Indian languages + English, several tones, 1000 characters per call
TRANSLATE_MODEL_FULL = "sarvam-translate:v1"    # all 22 scheduled languages, formal only, 2000 characters per call
TRANSLATE_LIMITS = {TRANSLATE_MODEL_MAYURA: 1000, TRANSLATE_MODEL_FULL: 2000}
MAYURA_LANGUAGES = {"hi", "bn", "gu", "kn", "ml", "mr", "od", "pa", "ta", "te", "en"}
TRANSLATE_MODES = {"formal", "modern-colloquial", "classic-colloquial", "code-mixed"}

# The names the keyboard shows (AiTools.kt) and the codes people might use, -> AKZSA language code.
_TRANSLATE_NAMES = {
    "english": "en", "hindi": "hi", "hinglish": "hinglish", "kannada": "kn", "tamil": "ta", "telugu": "te",
    "bengali": "bn", "bangla": "bn", "marathi": "mr", "gujarati": "gu", "malayalam": "ml", "punjabi": "pa",
    "odia": "od", "oriya": "od", "urdu": "ur", "assamese": "as", "nepali": "ne", "konkani": "kok",
    "kashmiri": "ks", "sindhi": "sd", "sanskrit": "sa", "santali": "sat", "manipuri": "mni", "bodo": "brx",
    "maithili": "mai", "dogri": "doi",
}


def translate_target(language: Optional[str]) -> Optional[str]:
    """'Kannada' / 'kn' / 'kn-IN' / 'Hinglish' -> AKZSA code, or None when Sarvam cannot translate into it
    (the route then keeps using the general model, which handles any language)."""
    value = (language or "").strip().lower().replace("_", "-")
    if not value:
        return None
    if value in _TRANSLATE_NAMES:
        return _TRANSLATE_NAMES[value]
    return normalise_language(value)


def translate_request(text: str, target: str, mayura_mode: str = "modern-colloquial") -> Dict[str, str]:
    """JSON body for /translate. Hinglish uses Mayura's code-mixed mode with Roman output; the 11 core languages use
    Mayura (natural, colloquial); every other language goes to Sarvam-Translate (formal only)."""
    mode = mayura_mode if mayura_mode in TRANSLATE_MODES else "modern-colloquial"
    body: Dict[str, str] = {
        "input": text,
        "source_language_code": "auto",
        "target_language_code": SARVAM_CODES["hi" if target == "hinglish" else target],
        "numerals_format": "international",
    }
    if target == "hinglish":
        body.update({"model": TRANSLATE_MODEL_MAYURA, "mode": "code-mixed", "output_script": "roman"})
    elif target in MAYURA_LANGUAGES:
        body.update({"model": TRANSLATE_MODEL_MAYURA, "mode": mode})
        if target != "en":
            body["output_script"] = "fully-native"
    else:
        body.update({"model": TRANSLATE_MODEL_FULL, "mode": "formal"})
    return body


def parse_translation(payload: Any) -> str:
    value = payload.get("translated_text") if isinstance(payload, dict) else None
    return value.strip() if isinstance(value, str) else ""


def split_text(text: str, limit: int) -> List[str]:
    """Cuts [text] into pieces of at most [limit] characters at sentence ends, then line ends, then spaces.
    Joining the pieces with '' gives back exactly [text] (each piece keeps its own trailing whitespace)."""
    if limit < 20:
        raise ValueError("limit is too small")
    pieces: List[str] = []
    buf = ""
    i, n = 0, len(text)
    sentence_end = ".!?\u0964\u0965\n"
    units: List[str] = []
    start = 0
    while i < n:
        ch = text[i]
        i += 1
        if ch in sentence_end:
            while i < n and text[i] in sentence_end + " \t":
                i += 1
            units.append(text[start:i])
            start = i
    if start < n:
        units.append(text[start:])
    for unit in units:
        while len(unit) > limit:                       # one sentence longer than the limit: cut at a space
            cut = unit.rfind(" ", 0, limit)
            cut = cut + 1 if cut > limit // 2 else limit
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.append(unit[:cut])
            unit = unit[cut:]
        if len(buf) + len(unit) > limit:
            pieces.append(buf)
            buf = ""
        buf += unit
    if buf:
        pieces.append(buf)
    return [p for p in pieces if p]
