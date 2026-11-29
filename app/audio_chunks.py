"""Splits long recordings into pieces Sarvam's synchronous endpoint accepts (it stops at 30 seconds of audio).

WAV is split in pure Python. Other formats (the app's M4A sessions) are decoded once with ffmpeg to 16 kHz mono PCM
and then split the same way. Cuts are placed at the quietest moment shortly before the limit, so words are not sliced
in half. If a recording cannot be decoded, [plan] returns None and the route sends it unchanged (the speech provider
then reports its own limit and the route falls back to Groq exactly as before).

Privacy: for non-WAV input ffmpeg needs a seekable file (an MP4 from the phone keeps its index at the end), so the
audio is written to a private temporary directory (memory-backed /dev/shm when present) and deleted immediately.
Nothing is kept, logged or sent anywhere except the speech provider.
"""
from __future__ import annotations

import functools
import io
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from array import array
from typing import List, NamedTuple, Optional

SYNC_LIMIT_SECONDS = 30.0
CHUNK_SECONDS = 25.0                 # target piece length: safely under the 30 s limit
SEARCH_SECONDS = 4.0                 # look for a pause in the last few seconds of each piece
MIN_CHUNK_SECONDS = 8.0              # never make a piece shorter than this just to find a pause
MAX_CHUNKS = 30                      # 20 MB of 64 kbit/s audio is about 40 min; this caps the work per request
PCM_RATE = 16_000
COMPRESSED_PROBE_BYTES = 200_000     # smaller compressed files are far below 30 s (64 kbit/s ~ 8 KB per second)
FFMPEG_TIMEOUT_S = 90


class Chunk(NamedTuple):
    wav: bytes
    seconds: float


class Plan(NamedTuple):
    chunks: List[Chunk]
    seconds: float


def pcm_to_wav(pcm: bytes, rate: int = PCM_RATE, channels: int = 1) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return out.getvalue()


def _from_le(raw: bytes) -> "array[int]":
    samples = array("h")
    samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def _to_le(samples: "array[int]") -> bytes:
    if sys.byteorder == "big":
        samples = array("h", samples)
        samples.byteswap()
    return samples.tobytes()


def _quietest_cut(samples: "array[int]", lo: int, hi: int, rate: int) -> int:
    """Index (in samples) of the quietest 40 ms window start between [lo, hi); hi when the range is too small."""
    window = max(1, int(rate * 0.04))
    if hi - lo < window * 2:
        return hi
    best_pos, best_energy = hi, None
    step = max(1, window // 2)
    pos = lo
    while pos + window <= hi:
        energy = 0
        for value in samples[pos:pos + window:4]:       # every 4th sample is plenty for an energy estimate
            energy += value * value
        if best_energy is None or energy < best_energy:
            best_energy, best_pos = energy, pos + window // 2
        pos += step
    return best_pos


def split_samples(samples: "array[int]", rate: int, chunk_seconds: float = CHUNK_SECONDS) -> List["array[int]"]:
    """Cuts mono 16-bit samples into pieces of at most [chunk_seconds], each cut at the quietest point near its end."""
    total = len(samples)
    max_len = int(chunk_seconds * rate)
    if total <= max_len:
        return [samples]
    pieces: List["array[int]"] = []
    start = 0
    while total - start > max_len:
        hi = start + max_len
        lo = max(start + int(MIN_CHUNK_SECONDS * rate), hi - int(SEARCH_SECONDS * rate))
        cut = _quietest_cut(samples, lo, hi, rate)
        cut = min(max(cut, start + 1), hi)
        pieces.append(samples[start:cut])
        start = cut
    if start < total:
        pieces.append(samples[start:])
    return pieces


def _read_wav(data: bytes) -> Optional[tuple]:
    """(mono samples, rate) of a 16-bit PCM WAV, or None when the bytes are not one."""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            if w.getsampwidth() != 2 or w.getcomptype() != "NONE":
                return None
            channels, rate, frames = w.getnchannels(), w.getframerate(), w.getnframes()
            raw = w.readframes(frames)
    except (wave.Error, EOFError, ValueError):
        return None
    samples = _from_le(raw)
    if channels > 1:
        samples = array("h", samples[::channels])         # first channel is enough for dictation
    return samples, rate


@functools.lru_cache(maxsize=1)
def find_ffmpeg() -> Optional[str]:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:                                                   # the pip wheel "imageio-ffmpeg" bundles a static binary
        import imageio_ffmpeg                              # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def decode_to_pcm(data: bytes, ffmpeg: Optional[str] = None) -> Optional[bytes]:
    """Any audio format ffmpeg knows -> 16 kHz mono 16-bit PCM, or None. The temporary file is removed straight away."""
    exe = ffmpeg or find_ffmpeg()
    if not exe:
        return None
    base = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    try:
        with tempfile.TemporaryDirectory(prefix="akzsa-", dir=base) as tmp:
            os.chmod(tmp, 0o700)
            source = os.path.join(tmp, "in.bin")
            with open(source, "wb") as handle:
                handle.write(data)
            result = subprocess.run(
                [exe, "-nostdin", "-v", "error", "-i", source, "-vn", "-ac", "1", "-ar", str(PCM_RATE), "-f", "s16le", "pipe:1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=FFMPEG_TIMEOUT_S, check=False,
            )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 and result.stdout else None


def plan(data: bytes, content_type: str = "", chunk_seconds: float = CHUNK_SECONDS) -> Optional[Plan]:
    """Chunks for a recording longer than the provider's limit, or None when it fits (or cannot be decoded).

    None means "send the recording as it is": short clips pay nothing for this feature."""
    kind = (content_type or "").lower()
    samples, rate = None, PCM_RATE
    if kind in {"audio/wav", "audio/x-wav"} or data[:4] == b"RIFF":
        decoded = _read_wav(data)
        if decoded is not None:
            samples, rate = decoded
    if samples is None:
        if len(data) < COMPRESSED_PROBE_BYTES:
            return None
        pcm = decode_to_pcm(data)
        if pcm is None:
            return None
        samples = _from_le(pcm)
        rate = PCM_RATE
    seconds = len(samples) / float(rate)
    if seconds <= SYNC_LIMIT_SECONDS - 1.0:
        return None
    pieces = split_samples(samples, rate, chunk_seconds)
    if len(pieces) > MAX_CHUNKS:
        return None
    chunks = [Chunk(pcm_to_wav(_to_le(piece), rate), len(piece) / float(rate)) for piece in pieces if len(piece)]
    return Plan(chunks, seconds) if len(chunks) > 1 else None


def join_transcripts(parts: List[str]) -> str:
    """Pieces are joined with one space; empty pieces (silence) are dropped."""
    return " ".join(p.strip() for p in parts if p and p.strip())
