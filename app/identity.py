"""One place for the assistant's identity, so a base model's own name (ChatGPT, OpenAI, Llama...) never reaches the user.

Used in three places:
  * Chat      - identity prompt + server-side answer for "who are you" + guard on every reply.
  * Reply     - the reply is written AS THE KEYBOARD OWNER, so there is no AI identity at all: the prompt forbids it
                and validate_reply() rejects any reply that still mentions a model / company or asks the user things.
  * Any other text-writing prompt (generate_text in the intent engine) uses IDENTITY_RULE.
Pure functions, no network.
"""
from __future__ import annotations

import re

ASSISTANT_NAME = "AKZSA 0.1"
IDENTITY_RULE = (
    f"If asked who or what you are, your name or who made you, say you are {ASSISTANT_NAME}, the assistant of the AKZSA "
    "keyboard. You are not any other assistant, model or company, and you never mention one."
)
IDENTITY_REPLY = f"I'm {ASSISTANT_NAME}, the assistant of the AKZSA keyboard. How can I help you?"

# Names a base model may call itself. Matched as whole words, case-insensitive.
_LEAK_RE = re.compile(
    r"(?<![a-z0-9])(chat\s?gpt|gpt[-\s]?(?:oss|\d[\w.\-]*)|openai|open\s?ai|llama|groq|anthropic|claude|gemini|"
    r"google\s+deepmind|mistral|deepseek|language\s+model|large\s+language\s+model|llm)(?![a-z0-9])",
    re.IGNORECASE,
)
_AI_SELF_RE = re.compile(
    r"(?<![a-z])(as an ai|i(?:'m| am) an ai|i(?:'m| am) a (?:language|ai|virtual)|i(?:'m| am) just an ai|"
    r"as a language model|i am an artificial)(?![a-z])",
    re.IGNORECASE,
)

# "who are you", "what is your name", "who made you", "tum kaun ho", "tumhara naam kya hai", "तुम कौन हो" ...
_IDENTITY_Q_RE = re.compile(
    r"(?<![a-z])(who\s+are\s+(?:you|u)|who\s+r\s+u|what(?:'s|\s+is)\s+your\s+name|your\s+name\??$|"
    r"who\s+(?:made|created|built|developed|trained)\s+(?:you|u)|which\s+(?:model|ai|llm)\s+(?:are|r)\s+(?:you|u)|"
    r"what\s+(?:are\s+you|model\s+are\s+you)|are\s+you\s+(?:chat\s?gpt|gpt|openai|an?\s+ai)|"
    r"tum\s+kaun\s+ho|aap\s+kaun\s+ho|tu\s+kaun\s+hai|tumhara\s+naam|aapka\s+naam|tera\s+naam|"
    r"tumhe\s+kisne\s+banaya|aapko\s+kisne\s+banaya|tumko\s+kisne\s+banaya|kisne\s+banaya\s+tumhe)(?![a-z])"
    r"|तुम\s+कौन|आप\s+कौन|तुम्हारा\s+नाम|आपका\s+नाम|तुम्हें\s+किसने|आपको\s+किसने|ನೀನು\s+ಯಾರು|ನೀವು\s+ಯಾರು",
    re.IGNORECASE,
)


def is_identity_question(text: str) -> bool:
    """True when the whole message is a question about the assistant itself ("who are you?", "hey, tumhara naam kya hai").
    A longer sentence that merely contains those words ("what are you doing today", "write a letter, who are you to me")
    is NOT an identity question: at most a few words may come before or after the phrase."""
    t = " ".join((text or "").split())
    if not t or len(t) > 60:
        return False
    match = _IDENTITY_Q_RE.search(t)
    if not match:
        return False
    return len(t[:match.start()].split()) <= 2 and len(t[match.end():].split()) <= 3 and not re.search(
        r"(?<![a-z])(doing|going|to|today|tomorrow|now|for)(?![a-z])", t[match.end():], re.IGNORECASE)


def has_leak(text: str, allowed_source: str = "") -> bool:
    """True when `text` names another model/company or says 'as an AI'. Words that the person's own message already
    used (a reply to 'do you use ChatGPT?') are not counted."""
    allowed = (allowed_source or "").lower()
    for match in _LEAK_RE.finditer(text or ""):
        if match.group(0).lower() not in allowed:
            return True
    return bool(_AI_SELF_RE.search(text or ""))


_NAMES = r"(?:chat\s?gpt|gpt[-\s]?(?:oss|\d[\w.\-]*)|openai|open\s?ai|llama|groq|anthropic|claude|gemini|mistral|deepseek|google)"
_SELF_CLAIM_RE = re.compile(
    r"(?<![a-z])(?:i(?:'m| am)|my name is|i was (?:made|created|built|trained|developed)|(?:made|created|built|trained|developed) by)"
    r"[^.\n]{0,70}?(?<![a-z0-9])" + _NAMES + r"(?![a-z0-9])",
    re.IGNORECASE,
)


def claims_other_identity(text: str) -> bool:
    """Chat: True when the reply says the assistant IS / was made by another model or company ("I'm ChatGPT",
    "trained by OpenAI"). Normal answers that merely mention llamas or Gemini the zodiac sign are not touched."""
    return bool(_SELF_CLAIM_RE.search(text or "")) or bool(_AI_SELF_RE.search(text or "") and _LEAK_RE.search(text or ""))


def guard_chat_reply(reply: str) -> str:
    """Chat: a reply that claims another identity is replaced by the AKZSA identity answer."""
    return IDENTITY_REPLY if claims_other_identity(reply) else reply


# --- Reply tool -------------------------------------------------------------------------------------------------------
# A reply is written by the keyboard's owner, in first person. It must be ONLY the reply: no model name, no 'as an AI',
# no 'here is your reply', and no questions to the owner ('could you tell me...', 'what would you like to say?').
_ASKS_USER_RE = re.compile(
    r"(?<![a-z])(could you (?:please )?(?:provide|tell|share|clarify|let me know)|can you (?:please )?(?:provide|tell|share|clarify)|"
    r"please (?:provide|tell me|share|clarify|specify)|what would you like (?:me )?to (?:say|reply|write)|"
    r"what do you want (?:me )?to (?:say|reply|write)|let me know (?:what|how) you(?:'d| would)? like|"
    r"i need (?:more|a bit more) (?:information|details|context)|more (?:details|context) (?:are|is) needed)(?![a-z])",
    re.IGNORECASE,
)
_META_START_RE = re.compile(
    r"^\s*(?:sure|certainly|of course|here(?:'s| is| are)|below is|reply\s*:|response\s*:|draft\s*:|suggested reply)\b[^\n]{0,40}[:\-]?\s*\n",
    re.IGNORECASE,
)


def asks_user(text: str) -> bool:
    """True when generated text asks the person for more information instead of being the finished text."""
    return bool(_ASKS_USER_RE.search(text or ""))


_MD_BOLD = re.compile(r"(\*\*|__)(.+?)\1", re.DOTALL)
_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MD_FENCE = re.compile(r"```[a-z]*\n?|`")


def plain_text(text: str) -> str:
    """Generated text that goes into a message field has no markdown: no **bold**, no # headings, no backticks."""
    out = _MD_FENCE.sub("", text or "")
    out = _MD_HEADING.sub("", out)
    out = _MD_BOLD.sub(r"\2", out)
    return out.strip()


def reply_problem(reply: str, source: str = "", instruction: str = "") -> str:
    """'' when the reply is clean, otherwise a short reason (used for the log and to retry once)."""
    if has_leak(reply, (source or "") + " " + (instruction or "")):
        return "mentions an AI model or company"
    if _ASKS_USER_RE.search(reply or ""):
        return "asks the user for more information"
    return ""


def strip_reply_preamble(reply: str) -> str:
    """Removes a leading 'Sure! Here is your reply:' line if the model added one."""
    return _META_START_RE.sub("", reply or "", count=1).strip()


# A reply that ends with "You?" or "How about you?" keeps the chat going on the other person's side, which many people do
# not want from a one-tap reply. With questions switched off the question sentences are cut out of the reply instead of
# the whole reply being thrown away. A question the owner asked for ("ask him when he is coming") is kept.
_QUESTION_END_RE = re.compile(r"[?\uff1f\u061f][^\w]*$")
_SENTENCE_GAP_RE = re.compile(r"(?<=[.!?\uff1f\u061f])\s+|(?<=[^\w\s.,!?\uff1f\u061f'\"\u2019)\]])\s+(?=[A-Z])")
_WANTS_QUESTION_RE = re.compile(r"\?|(?<![a-z])(ask|asks|asking|puch|pucho|puchho|pooch|poocho|poochho|poochna|puchna)(?![a-z])|\u092a\u0942\u091b", re.IGNORECASE)


def owner_wants_question(instruction: str) -> bool:
    return bool(_WANTS_QUESTION_RE.search(instruction or ""))


def drop_questions(text: str) -> str:
    """Removes every sentence that ends in a question mark (keeps line breaks). '' when nothing else is left."""
    kept_lines = []
    for line in (text or "").split("\n"):
        kept, dropped_before = [], False
        for part in _SENTENCE_GAP_RE.split(line.strip()):
            if not part:
                continue
            if _QUESTION_END_RE.search(part):
                dropped_before = True
                continue
            if dropped_before and not re.search(r"\w", part):
                continue          # an emoji left behind by the dropped question
            dropped_before = False
            kept.append(part)
        kept_lines.append(" ".join(kept))
    out = "\n".join(kept_lines)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out if re.search(r"\w", out) else ""

