import math
import os
import shutil
import subprocess
import tempfile
import unittest
from array import array

os.environ.setdefault("AKZSA_ENV", "development")

from app import audio_chunks

RATE = 16000


def speech_with_pauses(seconds, pause_every=10.0, pause_len=0.6):
    """Loud 'speech' (a tone) with short silences, so the splitter has pauses to find."""
    samples = array("h")
    for i in range(int(seconds * RATE)):
        t = i / RATE
        in_pause = (t % pause_every) > (pause_every - pause_len)
        samples.append(0 if in_pause else int(9000 * math.sin(2 * math.pi * 220 * t)))
    return samples


class SplitTests(unittest.TestCase):
    def test_short_audio_is_not_split(self):
        wav = audio_chunks.pcm_to_wav(speech_with_pauses(20).tobytes())
        self.assertIsNone(audio_chunks.plan(wav, "audio/wav"))

    def test_long_wav_is_split_under_the_limit_and_loses_nothing(self):
        samples = speech_with_pauses(95)
        plan = audio_chunks.plan(audio_chunks.pcm_to_wav(samples.tobytes()), "audio/wav")
        self.assertIsNotNone(plan)
        self.assertAlmostEqual(plan.seconds, 95, delta=0.01)
        self.assertGreaterEqual(len(plan.chunks), 4)
        for chunk in plan.chunks:
            self.assertLessEqual(chunk.seconds, audio_chunks.CHUNK_SECONDS + 0.01)
            self.assertLess(chunk.seconds, audio_chunks.SYNC_LIMIT_SECONDS)
        self.assertAlmostEqual(sum(c.seconds for c in plan.chunks), 95, delta=0.05)

    def test_cuts_land_in_pauses(self):
        samples = speech_with_pauses(95, pause_every=3.0, pause_len=0.5)      # real speech pauses every few seconds
        pieces = audio_chunks.split_samples(samples, RATE)
        position = 0
        for piece in pieces[:-1]:
            position += len(piece)
            t = position / RATE
            self.assertGreater(t % 3.0, 3.0 - 0.55, "cut at %.2fs is inside speech" % t)   # inside a pause

    def test_unsplittable_input_is_left_alone(self):
        self.assertIsNone(audio_chunks.plan(b"not audio at all", "audio/mp4"))
        self.assertIsNone(audio_chunks.plan(b"RIFFjunk", "audio/wav"))

    def test_stereo_wav(self):
        mono = speech_with_pauses(70)
        stereo = array("h")
        for v in mono:
            stereo.extend((v, v))
        import io, wave
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(stereo.tobytes())
        plan = audio_chunks.plan(out.getvalue(), "audio/wav")
        self.assertIsNotNone(plan)
        self.assertAlmostEqual(plan.seconds, 70, delta=0.01)

    def test_join(self):
        self.assertEqual(audio_chunks.join_transcripts([" mera naam ", "", "Rahul hai ", "  "]), "mera naam Rahul hai")


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
class FfmpegTests(unittest.TestCase):
    def test_m4a_longer_than_30_seconds_is_decoded_and_split(self):
        wav = audio_chunks.pcm_to_wav(speech_with_pauses(75).tobytes())
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = os.path.join(tmp, "a.wav"), os.path.join(tmp, "a.m4a")
            with open(src, "wb") as handle:
                handle.write(wav)
            done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-c:a", "aac", "-b:a", "64k", dst], capture_output=True)
            if done.returncode != 0:
                self.skipTest("this ffmpeg build has no AAC encoder")
            with open(dst, "rb") as handle:
                m4a = handle.read()
        self.assertGreater(len(m4a), audio_chunks.COMPRESSED_PROBE_BYTES)
        plan = audio_chunks.plan(m4a, "audio/mp4")
        self.assertIsNotNone(plan)
        self.assertAlmostEqual(plan.seconds, 75, delta=1.0)
        self.assertTrue(all(c.seconds < audio_chunks.SYNC_LIMIT_SECONDS for c in plan.chunks))
        self.assertTrue(all(c.wav[:4] == b"RIFF" for c in plan.chunks))

    def test_no_temp_files_are_left_behind(self):
        before = set(os.listdir("/dev/shm")) if os.path.isdir("/dev/shm") else set()
        audio_chunks.decode_to_pcm(audio_chunks.pcm_to_wav(speech_with_pauses(2).tobytes()))
        after = set(os.listdir("/dev/shm")) if os.path.isdir("/dev/shm") else set()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
