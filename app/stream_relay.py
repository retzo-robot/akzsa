"""Live dictation relay: phone <-> AKZSA server <-> Sarvam streaming speech-to-text.

Phone -> server (WebSocket /v1/voice/stream):
    binary frame        raw 16 kHz mono 16-bit little-endian PCM (any size; the app sends 20 ms frames in small groups)
    text {"type":"flush"}  finish the phrase heard so far now (the app does not need this: Sarvam's VAD ends phrases)
    text {"type":"stop"}   no more audio: finish the last phrase, then the server answers {"type":"done"} and closes
Server -> phone (JSON text):
    {"type":"ready","provider":"sarvam","model":...,"language":...}
    {"type":"speech","state":"start"|"end"}      voice activity (for a level indicator)
    {"type":"transcript","text":...}             one finished phrase, to be inserted in order
    {"type":"error","message":...,"fatal":true}  the session cannot continue (the app falls back to normal recording)
    {"type":"done","audio_seconds":...,"phrases":...}

This module is pure asyncio with injected endpoints, so it is unit-tested without a network. It never logs or stores
audio or text; it only counts bytes and phrases.
"""
from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Any, Awaitable, Callable, Dict, Optional, Protocol, Tuple

from app import audio_chunks, sarvam

BYTES_PER_SECOND = sarvam.STREAM_SAMPLE_RATE * 2
SEND_BYTES = 6400                 # 200 ms of audio per upstream message: few messages, still instant
MAX_AUDIO_SECONDS = 600           # same ten-minute ceiling as the app's live session
IDLE_SECONDS = 40.0               # no audio from the phone for this long: close the session
DRAIN_SECONDS = 4.0               # after "stop", wait at most this long for the last phrase
QUIET_AFTER_FLUSH_SECONDS = 1.2   # ...and stop waiting once nothing new arrives for this long


class StreamClosed(Exception):
    """The upstream socket is closed."""


class Upstream(Protocol):
    async def send(self, message: str) -> None: ...
    async def recv(self) -> str: ...          # raises StreamClosed when the socket is closed
    async def close(self) -> None: ...


ClientEvent = Optional[Tuple[str, Any]]      # ("audio", bytes) | ("text", str); None = the phone disconnected


def friendly_error(code: str) -> str:
    code = (code or "").lower()
    if "api_key" in code or "authentication" in code or "forbidden" in code:
        return "The server's speech-provider credentials need attention."
    if "rate" in code or "quota" in code:
        return "The speech provider is rate-limiting requests. Try again shortly."
    return "The live speech connection failed."


async def run(
    read_client: Callable[[], Awaitable[ClientEvent]],
    send_client: Callable[[Dict[str, Any]], Awaitable[None]],
    upstream: Upstream,
    *,
    max_audio_seconds: float = MAX_AUDIO_SECONDS,
    idle_seconds: float = IDLE_SECONDS,
    drain_seconds: float = DRAIN_SECONDS,
    quiet_after_flush: float = QUIET_AFTER_FLUSH_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> Dict[str, Any]:
    pending = bytearray()
    stats: Dict[str, Any] = {"audio_bytes": 0, "phrases": 0, "end_reason": "", "last_activity": clock()}

    async def send_pending(all_of_it: bool) -> None:
        while len(pending) >= SEND_BYTES or (all_of_it and len(pending) >= 2):
            size = SEND_BYTES if len(pending) >= SEND_BYTES else len(pending) - (len(pending) % 2)
            chunk = bytes(pending[:size])
            del pending[:size]
            wav = audio_chunks.pcm_to_wav(chunk, sarvam.STREAM_SAMPLE_RATE)
            await upstream.send(sarvam.stream_audio_message(base64.b64encode(wav).decode("ascii")))
        if all_of_it:
            pending.clear()

    async def client_pump() -> str:
        cap = int(max_audio_seconds * BYTES_PER_SECOND)
        while True:
            try:
                event = await asyncio.wait_for(read_client(), timeout=idle_seconds)
            except asyncio.TimeoutError:
                return "idle"
            if event is None:
                return "client_closed"
            kind, value = event
            if kind == "audio" and isinstance(value, (bytes, bytearray)):
                stats["audio_bytes"] += len(value)
                if stats["audio_bytes"] > cap:
                    return "limit"
                pending.extend(value)
                await send_pending(False)
            elif kind == "text":
                try:
                    message = json.loads(value)
                except (ValueError, TypeError):
                    continue
                action = message.get("type") if isinstance(message, dict) else None
                if action == "flush":
                    await send_pending(True)
                    await upstream.send(sarvam.STREAM_FLUSH_MESSAGE)
                elif action == "stop":
                    return "stop"

    async def upstream_pump() -> str:
        while True:
            try:
                raw = await upstream.recv()
            except StreamClosed:
                return "provider_closed"
            parsed = sarvam.parse_stream_message(raw)
            kind = parsed["kind"]
            if kind == "transcript":
                if parsed["text"]:
                    stats["phrases"] += 1
                    stats["last_activity"] = clock()
                    await send_client({"type": "transcript", "text": parsed["text"]})
            elif kind == "speech":
                stats["last_activity"] = clock()
                await send_client({"type": "speech", "state": parsed["state"]})
            elif kind == "error":
                await send_client({"type": "error", "message": friendly_error(parsed.get("code", "")), "fatal": True})
                return "provider_error"

    client_task = asyncio.ensure_future(client_pump())
    upstream_task = asyncio.ensure_future(upstream_pump())
    try:
        await asyncio.wait({client_task, upstream_task}, return_when=asyncio.FIRST_COMPLETED)
        if client_task.done():
            reason = client_task.result() if not client_task.cancelled() and client_task.exception() is None else "client_error"
            stats["end_reason"] = reason
            if reason in {"stop", "client_closed", "idle", "limit"} and not upstream_task.done():
                try:
                    await send_pending(True)
                    await upstream.send(sarvam.STREAM_FLUSH_MESSAGE)
                    flushed_at = clock()
                    stats["last_activity"] = flushed_at
                    while not upstream_task.done():
                        await asyncio.wait({upstream_task}, timeout=0.1)
                        now = clock()
                        if now - flushed_at >= drain_seconds or now - stats["last_activity"] >= quiet_after_flush:
                            break
                except StreamClosed:
                    pass
        else:
            stats["end_reason"] = upstream_task.result() if upstream_task.exception() is None else "provider_error"
            if stats["end_reason"] == "provider_closed":
                await send_client({"type": "error", "message": "The live speech connection was closed.", "fatal": True})
    finally:
        for task in (client_task, upstream_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(client_task, upstream_task, return_exceptions=True)
        try:
            await upstream.close()
        except Exception:
            pass
    stats["audio_seconds"] = round(stats["audio_bytes"] / BYTES_PER_SECOND, 1)
    try:
        await send_client({"type": "done", "audio_seconds": stats["audio_seconds"], "phrases": stats["phrases"]})
    except Exception:
        pass
    return stats
