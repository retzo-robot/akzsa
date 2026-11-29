import asyncio
import base64
import io
import json
import os
import unittest
import wave

os.environ.setdefault("AKZSA_ENV", "development")

from app import sarvam, stream_relay


class FakeUpstream:
    """Pretends to be Sarvam's socket: records what it is sent and answers from a queue."""

    def __init__(self):
        self.sent, self.inbox, self.closed = [], asyncio.Queue(), False

    async def send(self, message):
        self.sent.append(json.loads(message))
        if message == sarvam.STREAM_FLUSH_MESSAGE:
            await self.inbox.put(json.dumps({"type": "data", "data": {"transcript": "last phrase"}}))

    async def recv(self):
        item = await self.inbox.get()
        if item is None:
            raise stream_relay.StreamClosed()
        return item

    async def close(self):
        self.closed = True


class FakeClient:
    def __init__(self, events):
        self.events, self.out = list(events), []

    async def read(self):
        if self.events:
            item = self.events.pop(0)
            if callable(item):
                item = await item()
            return item
        await asyncio.sleep(3600)

    async def send(self, message):
        self.out.append(message)


def pcm(seconds):
    return b"\x01\x00" * int(16000 * seconds)


class RelayTests(unittest.IsolatedAsyncioTestCase):
    async def run_relay(self, client, upstream, **kw):
        kw.setdefault("drain_seconds", 1.0)
        kw.setdefault("quiet_after_flush", 0.3)
        return await asyncio.wait_for(stream_relay.run(client.read, client.send, upstream, **kw), 10)

    async def test_audio_is_wrapped_as_wav_and_forwarded_in_200ms_messages(self):
        up, client = FakeUpstream(), FakeClient([("audio", pcm(0.5)), ("text", '{"type":"stop"}')])
        stats = await self.run_relay(client, up)
        audio = [m for m in up.sent if "audio" in m]
        self.assertEqual(len(audio), 3)       # 0.5 s = 2 full 200 ms messages + the 100 ms rest on stop
        first = audio[0]["audio"]
        self.assertEqual((first["sample_rate"], first["encoding"]), (16000, "audio/wav"))
        with wave.open(io.BytesIO(base64.b64decode(first["data"]))) as w:
            self.assertEqual((w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()), (16000, 1, 2, 3200))
        self.assertIn({"type": "flush"}, up.sent)
        self.assertEqual(stats["end_reason"], "stop")
        self.assertAlmostEqual(stats["audio_seconds"], 0.5, places=1)

    async def test_transcripts_reach_the_phone_in_order_and_last_phrase_is_drained(self):
        up = FakeUpstream()
        for text in ("pehla", "doosra"):
            await up.inbox.put(json.dumps({"type": "data", "data": {"transcript": text}}))
        await up.inbox.put(json.dumps({"type": "events", "data": {"signal_type": "START_SPEECH"}}))
        client = FakeClient([("audio", pcm(0.2)), ("text", '{"type":"stop"}')])
        stats = await self.run_relay(client, up)
        texts = [m["text"] for m in client.out if m["type"] == "transcript"]
        self.assertEqual(texts, ["pehla", "doosra", "last phrase"])
        self.assertIn({"type": "speech", "state": "start"}, client.out)
        self.assertEqual(client.out[-1]["type"], "done")
        self.assertEqual(stats["phrases"], 3)
        self.assertTrue(up.closed)

    async def test_provider_error_is_fatal_and_friendly(self):
        up = FakeUpstream()
        await up.inbox.put(json.dumps({"type": "error", "data": {"error": "secret details", "code": "invalid_api_key_error"}}))
        client = FakeClient([])
        stats = await self.run_relay(client, up)
        errors = [m for m in client.out if m["type"] == "error"]
        self.assertEqual(len(errors), 1)
        self.assertTrue(errors[0]["fatal"])
        self.assertNotIn("secret", errors[0]["message"])
        self.assertEqual(stats["end_reason"], "provider_error")

    async def test_provider_hangup_is_reported(self):
        up = FakeUpstream()
        await up.inbox.put(None)
        client = FakeClient([])
        stats = await self.run_relay(client, up)
        self.assertEqual(stats["end_reason"], "provider_closed")
        self.assertTrue(any(m["type"] == "error" and m["fatal"] for m in client.out))

    async def test_audio_cap_ends_the_session(self):
        up, client = FakeUpstream(), FakeClient([("audio", pcm(1.0)), ("audio", pcm(1.0))])
        stats = await self.run_relay(client, up, max_audio_seconds=1.5)
        self.assertEqual(stats["end_reason"], "limit")

    async def test_idle_phone_ends_the_session(self):
        up, client = FakeUpstream(), FakeClient([])
        stats = await self.run_relay(client, up, idle_seconds=0.2)
        self.assertEqual(stats["end_reason"], "idle")

    async def test_phone_disconnect_still_finishes_the_phrase(self):
        up, client = FakeUpstream(), FakeClient([("audio", pcm(0.3)), None])
        stats = await self.run_relay(client, up)
        self.assertEqual(stats["end_reason"], "client_closed")
        self.assertIn({"type": "flush"}, up.sent)

    async def test_manual_flush_and_junk_text_are_handled(self):
        up, client = FakeUpstream(), FakeClient([("audio", pcm(0.1)), ("text", "not json"), ("text", '{"type":"flush"}'), ("text", '{"type":"stop"}')])
        await self.run_relay(client, up)
        self.assertGreaterEqual(sum(1 for m in up.sent if m == {"type": "flush"}), 1)

    def test_friendly_errors(self):
        self.assertIn("credentials", stream_relay.friendly_error("authentication_error"))
        self.assertIn("rate-limiting", stream_relay.friendly_error("rate_limit_exceeded_error"))
        self.assertIn("failed", stream_relay.friendly_error(""))


if __name__ == "__main__":
    unittest.main()
