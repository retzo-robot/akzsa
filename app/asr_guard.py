"""Guards against speech-to-text output that is not what the user said.

Why this exists: Whisper treats its `prompt` as preceding transcript text. On quiet, very short or noisy audio it
can return the prompt itself (or familiar subtitle boilerplate such as "Thanks for watching") as the "dictation".
Inserting that into the user's text field is worse than inserting nothing.
"""
from __future__ import annotations

import re
from typing import Optional

_PUNCT = re.compile(r"[^\w\u0900-\u097F\u0C80-\u0CFF]+", re.UNICODE)

# Multi-word subtitle boilerplate only. Single words/short phrases such as "Thank you" are deliberately NOT
# listed: a person can really dictate them, and rejecting them would drop real speech.
_BOILERPLATE = {
    "thanks for watching",
    "thank you for watching",
    "thanks for watching and see you next time",
    "please subscribe",
    "please subscribe to my channel",
    "like and subscribe",
    "don t forget to subscribe",
    "subtitles by the amara org community",
    "subtitles by amara org",
    "transcribed by",
    "www mooji org",
}
# The same boilerplate Whisper invents on silence in Hindi and Kannada (multi-word only, like the English list).
_BOILERPLATE.update({
    "देखने के लिए धन्यवाद",
    "वीडियो देखने के लिए धन्यवाद",
    "वीडियो देखने के लिए शुक्रिया",
    "चैनल को सब्सक्राइब करें",
    "चैनल को सब्सक्राइब कीजिए",
    "सब्सक्राइब करना न भूलें",
    "ವೀಕ್ಷಿಸಿದ್ದಕ್ಕೆ ಧನ್ಯವಾದಗಳು",
    "ನೋಡಿದ್ದಕ್ಕೆ ಧನ್ಯವಾದಗಳು",
    "ಚಾನೆಲ್ ಅನ್ನು ಸಬ್ಸ್ಕ್ರೈಬ್ ಮಾಡಿ",
    "ಸಬ್ಸ್ಕ್ರೈಬ್ ಮಾಡಲು ಮರೆಯಬೇಡಿ",
})
SHORT_AUDIO_BYTES = 48 * 1024  # roughly <= 6 s of 64 kbps AAC


def normalize(text: str) -> str:
    return _PUNCT.sub(" ", (text or "").lower()).strip()


_BOILERPLATE = {normalize(entry) for entry in _BOILERPLATE}


def is_prompt_echo(transcript: str, prompt: Optional[str]) -> bool:
    """True when the transcript is (mostly) the prompt text coming back."""
    t, p = normalize(transcript), normalize(prompt or "")
    if not t or not p:
        return False
    words = t.split()
    if len(words) >= 6 and t in p:
        return True
    if len(words) >= 4:
        prompt_words = set(p.split())
        overlap = sum(1 for w in words if w in prompt_words) / len(words)
        return overlap >= 0.8
    return False


def is_context_repeat(transcript: str, context: Optional[str]) -> bool:
    """True when a phrase is a verbatim copy (6+ words) of the session context that was sent as the prompt tail:
    Whisper sometimes repeats its prompt on noise-only audio. Shorter or partial overlaps are real speech."""
    t, c = normalize(transcript), normalize(context or "")
    return bool(t) and bool(c) and len(t.split()) >= 6 and t in c


def is_silence_hallucination(transcript: str, audio_bytes: int) -> bool:
    t = normalize(transcript)
    return audio_bytes < SHORT_AUDIO_BYTES and t in _BOILERPLATE


# --- more guards: sound tags, loops, wrong script --------------------------------------------------------------------
# "[Music]", "(applause)", "♪ ♪", "*silence*": Whisper's way of writing noise. Never text the person said.
_SOUND_TAG_ONLY = re.compile(r"^[\s\[\]\(\)\{\}\*\u266a\u266b\u266c\u2669#~_\-.,!?]*$")
_BRACKETED = re.compile(r"[\[\(\{\*][^\]\)\}\*]{0,40}[\]\)\}\*]")


def is_sound_tag_only(transcript: str) -> bool:
    """True when the transcript is only noise markers such as [Music], (applause), *silence* or music notes."""
    t = (transcript or "").strip()
    if not t:
        return False
    without_tags = _BRACKETED.sub(" ", t)
    return bool(_SOUND_TAG_ONLY.match(without_tags))


MAX_WORD_REPEAT = 6        # the same word this many times in a row = a decoder loop ("the the the the the the")
MAX_PHRASE_REPEAT = 4      # the same 2-4 word phrase this many times in a row


def is_repetition_loop(transcript: str) -> bool:
    """True when the transcript is a speech-to-text loop: one word 6+ times in a row, or one short phrase 4+ times."""
    words = normalize(transcript).split()
    if len(words) < MAX_PHRASE_REPEAT * 2:
        return False
    run = 1
    for previous, current in zip(words, words[1:]):
        run = run + 1 if current == previous else 1
        if run >= MAX_WORD_REPEAT:
            return True
    for size in (2, 3, 4):
        for start in range(0, len(words) - size * MAX_PHRASE_REPEAT + 1):
            chunk = words[start:start + size]
            if all(words[start + i * size:start + (i + 1) * size] == chunk for i in range(1, MAX_PHRASE_REPEAT)):
                return True
    return False


_FOREIGN_SCRIPT = re.compile(
    r"[\u0400-\u04FF\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\u0600-\u06FF\u0590-\u05FF]"
)
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_SCRIPT_CHECKED = {"en", "hi", "kn", "hinglish"}


def is_wrong_script(transcript: str, language: str) -> bool:
    """For English, Hindi, Kannada and Hinglish: True when most letters are Cyrillic, Chinese, Japanese, Korean,
    Arabic or Hebrew. That is what Whisper produces for noise, never what these speakers said."""
    if language not in _SCRIPT_CHECKED:
        return False
    letters = _LETTER.findall(transcript or "")
    if not letters:
        return False
    foreign = sum(1 for ch in letters if _FOREIGN_SCRIPT.match(ch))
    return foreign / len(letters) >= 0.5
