"""Identity (never ChatGPT) and the Reply tool's 'only the reply' rules."""
import asyncio
import json

import pytest

from app import identity, transform


@pytest.mark.parametrize("text", ["who are you", "Hey, who are you bro", "tum kaun ho", "tumhara naam kya hai", "तुम कौन हो",
                                  "what is your name", "who made you", "are you chatgpt"])
def test_identity_questions_are_detected(text):
    assert identity.is_identity_question(text)


@pytest.mark.parametrize("text", ["what are you doing today", "write a letter, who are you to me", "who are you to judge me",
                                  "who is the prime minister", "explain how chatgpt works"])
def test_other_questions_are_not_identity_questions(text):
    assert not identity.is_identity_question(text)


def test_chat_reply_claiming_another_identity_is_replaced():
    assert identity.guard_chat_reply("I'm ChatGPT, a large language model trained by OpenAI.") == identity.IDENTITY_REPLY
    assert identity.guard_chat_reply("A llama is an animal from Peru.") == "A llama is an animal from Peru."


def test_reply_prompt_has_no_ai_identity_and_never_asks():
    prompt = transform.build_system_prompt("reply", "neutral")
    assert "first person" in prompt and "NEVER ask the owner" in prompt and "ONLY the reply" in prompt


@pytest.mark.parametrize("bad", ["I'm ChatGPT, nice to meet you", "As an AI, I can't reply to that.",
                                 "Could you please provide more details about what to say?",
                                 "What would you like to say?"])
def test_bad_replies_are_rejected(bad):
    assert transform.validate_output("reply", "who are you", bad) is None


def test_good_reply_passes_and_preamble_is_removed():
    assert transform.validate_output("reply", "who are you", "Sure! Here's your reply:\nIt's me, call you later.") == "It's me, call you later."
    assert transform.validate_output("reply", "do you use chatgpt?", "Yes, I use ChatGPT sometimes.") == "Yes, I use ChatGPT sometimes."


def test_chat_endpoint_answers_who_are_you_without_calling_the_model(monkeypatch):
    from fastapi.testclient import TestClient
    import app.main as main

    async def boom(*a, **k):
        raise AssertionError("the model must not be called for identity questions")

    monkeypatch.setattr(main, "provider_slot", boom, raising=False)
    client = TestClient(main.app)
    response = client.post("/v1/ai/chat", json={"messages": [{"role": "user", "content": "who are you"}]})
    assert response.status_code == 200, response.text
    assert "AKZSA" in response.json()["reply"]
    assert "chatgpt" not in response.json()["reply"].lower()
