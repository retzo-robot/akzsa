"""Route-level tests for the Sarvam feature batch: phonetic typing, Sarvam translation, long recordings, live dictation.

They need fastapi (installed in CI through requirements.txt) and are skipped when it is missing.
The pure helpers behind them are covered by test_translit, test_sarvam_text, test_audio_chunks and test_stream_relay."""
import asyncio
import json
import math
import os
import unittest
from array import array
from unittest.mock import patch

os.environ.setdefault("AKZSA_ENV", "development")

from app import audio_chunks, sarvam, stream_relay

try:
    from fastapi.testclient import TestClient
    import app.main as main
except ModuleNotFoundError:
    main = None


class FakeResponse:
    def __init__(self, status_code, payload): self.status_code, self._payload = status_code, payload
    def json(self): return self._payload


class FakeAsyncClient:
    responses, calls = [], []
    def __init__(self, *a, **k): pass
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False
    async def post(self, url, **kwargs):
        self.calls.append((url, kwargs)); return self.responses.pop(0)


def groq_reply(text):
    return FakeResponse(200, {"choices": [{"message": {"content": json.dumps({"text": text})}}]})


class _Base(unittest.TestCase):
    def setUp(self):
        FakeAsyncClient.calls = []
        FakeAsyncClient.responses = []
        self.client = TestClient(main.app)
        self.patches = [patch.object(main, "SERVER_TOKEN", ""), patch.object(main.httpx, "AsyncClient", FakeAsyncClient),
                        patch.object(main, "SARVAM_API_KEY", "sv-key"), patch.object(main, "GROQ_API_KEY", "gq-key")]
        for p in self.patches: p.start()

    def tearDown(self):
        for p in self.patches: p.stop()


@unittest.skipIf(main is None, "fastapi not installed")
class PhoneticTypingTests(_Base):
    def convert(self, text, language="hi"):
        return self.client.post("/v1/typing/transliterate", json={"text": text, "language": language})

    def test_namaste(self):
        FakeAsyncClient.responses = [FakeResponse(200, {"transliterated_text": "नमस्ते", "source_language_code": "en-IN"})]
        r = self.convert("namaste")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual((r.json()["text"], r.json()["cached"]), ("नमस्ते", False))
        url, kw = FakeAsyncClient.calls[0]
        self.assertEqual(url, "https://api.sarvam.ai/transliterate")
        self.assertEqual(kw["json"]["target_language_code"], "hi-IN")
        self.assertEqual(kw["headers"], {"api-subscription-key": "sv-key"})
        self.assertNotIn("sv-key", r.text)

    def test_second_request_is_served_from_the_cache(self):
        FakeAsyncClient.responses = [FakeResponse(200, {"transliterated_text": "ಹಲೋ"})]
        self.assertFalse(self.convert("hello", "kn").json()["cached"])
        again = self.convert("Hello", "kn-IN").json()
        self.assertTrue(again["cached"])
        self.assertEqual(len(FakeAsyncClient.calls), 1)

    def test_languages_sarvam_cannot_type_are_rejected(self):
        for language in ("ur", "en", "hinglish", "fr"):
            self.assertEqual(self.convert("abc", language).status_code, 422, language)

    def test_digits_are_returned_unchanged_without_a_provider_call(self):
        r = self.convert("2026")
        self.assertEqual((r.status_code, r.json()["text"], r.json()["provider"]), (200, "2026", "none"))
        self.assertEqual(FakeAsyncClient.calls, [])

    def test_provider_errors_are_mapped(self):
        for status, want in ((429, 429), (401, 503), (403, 503), (500, 502)):
            FakeAsyncClient.responses = [FakeResponse(status, {})]
            self.assertEqual(self.convert("kaise%d" % status).status_code, want, status)

    def test_not_configured(self):
        with patch.object(main, "SARVAM_API_KEY", ""):
            self.assertEqual(self.convert("namaste").status_code, 503)

    def test_requires_the_server_token(self):
        with patch.object(main, "SERVER_TOKEN", "secret"):
            self.assertEqual(self.convert("namaste").status_code, 401)

    def test_rate_limited_per_install(self):
        main.TRANSLIT_LIMITER.per_install.limit = 2
        try:
            FakeAsyncClient.responses = [FakeResponse(200, {"transliterated_text": "क"}), FakeResponse(200, {"transliterated_text": "ख"})]
            self.assertEqual(self.convert("ka").status_code, 200)
            self.assertEqual(self.convert("kha").status_code, 200)
            self.assertEqual(self.convert("ga").status_code, 429)
        finally:
            main.TRANSLIT_LIMITER.per_install.limit = main._int_env("AKZSA_RATE_TRANSLIT_PER_MIN", 240)

    def test_health_reports_the_new_features(self):
        health = self.client.get("/health").json()
        self.assertTrue(health["phonetic_typing_configured"])
        self.assertTrue(health["sarvam_translate_configured"])
        self.assertTrue(health["live_dictation_configured"])
        self.assertIn("long_audio_chunking", health)


@unittest.skipIf(main is None, "fastapi not installed")
class TranslateTests(_Base):
    def translate(self, language, text="How are you? I am fine."):
        return self.client.post("/v1/ai/transform", json={"task": "translate", "text": text, "language": language})

    def test_hindi_uses_sarvam_mayura(self):
        FakeAsyncClient.responses = [FakeResponse(200, {"translated_text": "आप कैसे हैं? मैं ठीक हूँ।"})]
        r = self.translate("Hindi")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual((r.json()["provider"], r.json()["model"]), ("sarvam", "mayura:v1"))
        url, kw = FakeAsyncClient.calls[0]
        self.assertEqual((url, kw["json"]["target_language_code"], kw["json"]["mode"]), (sarvam.SARVAM_TRANSLATE_URL, "hi-IN", "modern-colloquial"))

    def test_hinglish_is_code_mixed_roman(self):
        FakeAsyncClient.responses = [FakeResponse(200, {"translated_text": "Aap kaise ho?"})]
        r = self.translate("Hinglish", "How are you?")
        self.assertEqual(r.status_code, 200, r.text)
        body = FakeAsyncClient.calls[0][1]["json"]
        self.assertEqual((body["mode"], body["output_script"]), ("code-mixed", "roman"))

    def test_sarvam_failure_falls_back_to_groq(self):
        FakeAsyncClient.responses = [FakeResponse(500, {}), groq_reply("आप कैसे हैं?")]
        r = self.translate("Hindi")
        self.assertEqual((r.status_code, r.json()["provider"]), (200, "groq"))

    def test_other_languages_stay_on_groq(self):
        FakeAsyncClient.responses = [groq_reply("Comment ça va ?")]
        r = self.translate("French")
        self.assertEqual((r.status_code, r.json()["provider"]), (200, "groq"))

    def test_groq_only_setup_is_unchanged(self):
        FakeAsyncClient.responses = [groq_reply("नमस्ते")]
        with patch.object(main, "SARVAM_API_KEY", ""):
            self.assertEqual(self.translate("Hindi").json()["provider"], "groq")

    def test_sarvam_only_setup_translates_but_does_not_rewrite(self):
        with patch.object(main, "GROQ_API_KEY", ""):
            FakeAsyncClient.responses = [FakeResponse(200, {"translated_text": "नमस्ते"})]
            self.assertEqual(self.translate("Hindi", "Hello").status_code, 200)
            r = self.client.post("/v1/ai/transform", json={"task": "rewrite", "text": "hi", "style": "fix"})
            self.assertEqual(r.status_code, 503)

    def test_long_text_is_translated_in_pieces_and_rejoined_in_order(self):
        text = " ".join("Sentence number %d is right here." % i for i in range(60))
        pieces = sarvam.split_text(text, 1000)
        FakeAsyncClient.responses = [FakeResponse(200, {"translated_text": "T%d." % i}) for i in range(len(pieces))]
        r = self.translate("Kannada", text)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(FakeAsyncClient.calls), len(pieces))
        self.assertTrue(r.json()["text"].startswith("T0."))


def _speech(seconds):
    samples = array("h")
    for i in range(int(seconds * 16000)):
        t = i / 16000
        samples.append(0 if (t % 3.0) > 2.5 else int(9000 * math.sin(2 * math.pi * 220 * t)))
    return samples


@unittest.skipIf(main is None, "fastapi not installed")
class LongRecordingTests(_Base):
    def post(self, wav, language="hinglish"):
        return self.client.post("/v1/voice/transcribe", content=wav,
                                headers={"Content-Type": "audio/wav", "X-AKZSA-Language": language, "X-AKZSA-Polish": "false"})

    def test_recording_over_30_seconds_is_split_and_joined(self):
        wav = audio_chunks.pcm_to_wav(_speech(70).tobytes())
        expected = len(audio_chunks.plan(wav, "audio/wav").chunks)
        self.assertGreaterEqual(expected, 3)
        FakeAsyncClient.responses = [FakeResponse(200, {"transcript": "part%d" % i}) for i in range(expected)]
        r = self.post(wav)
        self.assertEqual(r.status_code, 200, r.text)
        data = r.json()
        self.assertEqual((data["provider"], data["chunks"], data["audio_seconds"]), ("sarvam", expected, 70.0))
        self.assertEqual(r.headers["X-AKZSA-Provider"], "sarvam")
        self.assertTrue(data["text"].startswith("part0"))
        self.assertTrue(all(url == sarvam.SARVAM_STT_URL for url, _ in FakeAsyncClient.calls))
        self.assertEqual(len(FakeAsyncClient.calls), expected)

    def test_short_recording_is_sent_as_is(self):
        wav = audio_chunks.pcm_to_wav(_speech(5).tobytes())
        FakeAsyncClient.responses = [FakeResponse(200, {"transcript": "mera naam"})]
        data = self.post(wav).json()
        self.assertEqual((data["provider"], data["chunks"], data["fallback_from"]), ("sarvam", 1, None))

    def test_failing_piece_falls_back_to_groq_with_the_whole_recording(self):
        wav = audio_chunks.pcm_to_wav(_speech(70).tobytes())
        sarvam_calls = []

        class Routing(FakeAsyncClient):
            async def post(self, url, **kwargs):          # by URL, so the order of the parallel pieces does not matter
                if url == sarvam.SARVAM_STT_URL:
                    sarvam_calls.append(url)
                    return FakeResponse(400, {}) if len(sarvam_calls) == 2 else FakeResponse(200, {"transcript": "ok"})
                return FakeResponse(200, {"text": "poora recording"})

        with patch.object(main.httpx, "AsyncClient", Routing):
            r = self.post(wav)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual((r.json()["provider"], r.json()["fallback_from"]), ("groq", "sarvam"))
        self.assertEqual(r.json()["text"], "poora recording")


@unittest.skipIf(main is None, "fastapi not installed")
class LiveDictationTests(_Base):
    def setUp(self):
        super().setUp()
        self.urls = []

        class FakeUpstream:
            def __init__(self): self.inbox, self.sent = asyncio.Queue(), []
            async def send(self, message):
                self.sent.append(message)
                if json.loads(message).get("type") == "flush":
                    await self.inbox.put(json.dumps({"type": "data", "data": {"transcript": "mera naam rahul hai"}}))
            async def recv(self): return await self.inbox.get()
            async def close(self): pass

        async def fake_connect(url):
            self.urls.append(url)
            return FakeUpstream()

        original = stream_relay.run

        async def quick(*args, **kwargs):
            return await original(*args, drain_seconds=1.0, quiet_after_flush=0.3, **kwargs)

        self.extra = [patch.object(main, "_connect_sarvam_stream", fake_connect), patch.object(main.stream_relay, "run", quick)]
        for p in self.extra: p.start()

    def tearDown(self):
        for p in self.extra: p.stop()
        super().tearDown()

    def test_session_streams_audio_and_returns_phrases(self):
        with self.client.websocket_connect("/v1/voice/stream", headers={"X-AKZSA-Language": "hinglish"}) as ws:
            self.assertEqual(ws.receive_json()["type"], "ready")
            ws.send_bytes(b"\x01\x00" * 3200)
            ws.send_text(json.dumps({"type": "stop"}))
            seen = []
            while True:
                message = ws.receive_json()
                seen.append(message)
                if message["type"] == "done":
                    break
        phrases = [m["text"] for m in seen if m["type"] == "transcript"]
        self.assertEqual(phrases, ["mera naam rahul hai"])
        self.assertIn("mode=translit", self.urls[0])
        self.assertIn("language-code=hi-IN", self.urls[0])

    def test_wrong_token_is_refused_with_a_message(self):
        with patch.object(main, "SERVER_TOKEN", "secret"):
            with self.client.websocket_connect("/v1/voice/stream", headers={"X-AKZSA-Language": "hi", "Authorization": "Bearer nope"}) as ws:
                message = ws.receive_json()
        self.assertEqual((message["type"], message["fatal"]), ("error", True))
        self.assertEqual(self.urls, [])

    def test_unsupported_language_and_missing_key_are_refused(self):
        with self.client.websocket_connect("/v1/voice/stream", headers={"X-AKZSA-Language": "fr"}) as ws:
            self.assertEqual(ws.receive_json()["type"], "error")
        with patch.object(main, "SARVAM_API_KEY", ""):
            with self.client.websocket_connect("/v1/voice/stream", headers={"X-AKZSA-Language": "hi"}) as ws:
                self.assertIn("not configured", ws.receive_json()["message"])

    def test_can_be_switched_off(self):
        with patch.object(main, "LIVE_DICTATION_ENABLED", False):
            with self.client.websocket_connect("/v1/voice/stream", headers={"X-AKZSA-Language": "hi"}) as ws:
                self.assertEqual(ws.receive_json()["type"], "error")


if __name__ == "__main__":
    unittest.main()
