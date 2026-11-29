import json
import os
import unittest
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("AKZSA_ENV", "development")

from app import sarvam


class TranslateTargetTests(unittest.TestCase):
    def test_names_and_codes(self):
        for raw, want in (("Hindi", "hi"), ("Kannada", "kn"), ("Hinglish", "hinglish"), ("English", "en"), ("kn-IN", "kn"),
                          ("Odia", "od"), ("Urdu", "ur"), ("Bangla", "bn"), ("tamil", "ta")):
            self.assertEqual(sarvam.translate_target(raw), want, raw)

    def test_unknown_language_stays_with_the_general_model(self):
        for raw in ("French", "Klingon", "", None):
            self.assertIsNone(sarvam.translate_target(raw), raw)


class TranslateRequestTests(unittest.TestCase):
    def test_hindi_uses_mayura_native(self):
        body = sarvam.translate_request("How are you?", "hi")
        self.assertEqual(body["model"], "mayura:v1")
        self.assertEqual((body["target_language_code"], body["source_language_code"]), ("hi-IN", "auto"))
        self.assertEqual((body["mode"], body["output_script"]), ("modern-colloquial", "fully-native"))

    def test_english_target_has_no_output_script(self):
        body = sarvam.translate_request("नमस्ते", "en")
        self.assertEqual(body["target_language_code"], "en-IN")
        self.assertNotIn("output_script", body)

    def test_hinglish_is_code_mixed_roman(self):
        body = sarvam.translate_request("I will call you tomorrow", "hinglish")
        self.assertEqual((body["model"], body["mode"], body["output_script"], body["target_language_code"]),
                         ("mayura:v1", "code-mixed", "roman", "hi-IN"))

    def test_other_languages_use_sarvam_translate_formal(self):
        body = sarvam.translate_request("Good morning", "ur")
        self.assertEqual((body["model"], body["mode"], body["target_language_code"]), ("sarvam-translate:v1", "formal", "ur-IN"))
        self.assertNotIn("output_script", body)

    def test_bad_mode_falls_back(self):
        self.assertEqual(sarvam.translate_request("x", "hi", "bogus")["mode"], "modern-colloquial")
        self.assertEqual(sarvam.translate_request("x", "hi", "formal")["mode"], "formal")

    def test_parse(self):
        self.assertEqual(sarvam.parse_translation({"translated_text": " नमस्ते "}), "नमस्ते")
        for junk in (None, [], {}, {"translated_text": 3}):
            self.assertEqual(sarvam.parse_translation(junk), "")


class SplitTextTests(unittest.TestCase):
    def check(self, text, limit):
        pieces = sarvam.split_text(text, limit)
        self.assertEqual("".join(pieces), text)                       # nothing lost, nothing added
        for piece in pieces:
            self.assertLessEqual(len(piece), limit)
        return pieces

    def test_short_text_is_one_piece(self):
        self.assertEqual(sarvam.split_text("Hello there.", 100), ["Hello there."])

    def test_splits_at_sentences(self):
        text = "First sentence here. Second sentence here! Third one? और यह चौथा वाक्य है। पांचवां भी।"
        pieces = self.check(text, 45)
        self.assertGreater(len(pieces), 1)
        self.assertTrue(pieces[0].rstrip().endswith((".", "!", "?")))

    def test_keeps_newlines(self):
        self.check("line one\nline two\n\nline three", 20)

    def test_long_sentence_is_cut_at_spaces(self):
        text = " ".join(["word"] * 200)
        pieces = self.check(text, 100)
        self.assertTrue(all(p.endswith(" ") or p is pieces[-1] for p in pieces))

    def test_unbroken_text_is_hard_cut(self):
        self.check("x" * 450, 100)

    def test_empty(self):
        self.assertEqual(sarvam.split_text("", 100), [])


class StreamTests(unittest.TestCase):
    def test_url(self):
        url = sarvam.stream_url("hinglish", "saaras:v4", "translit", ["Akzsa"])
        parsed = urlparse(url)
        self.assertEqual((parsed.scheme, parsed.netloc, parsed.path), ("wss", "api.sarvam.ai", "/speech-to-text/ws"))
        q = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        self.assertEqual((q["language-code"], q["mode"], q["model"], q["sample_rate"]), ("hi-IN", "translit", "saaras:v4", "16000"))
        self.assertEqual((q["vad_signals"], q["flush_signal"], q["high_vad_sensitivity"]), ("true", "true", "true"))
        self.assertEqual(json.loads(q["keyterms"]), ["Akzsa"])

    def test_url_for_hindi_is_transcribe(self):
        q = parse_qs(urlparse(sarvam.stream_url("hi")).query)
        self.assertEqual((q["language-code"], q["mode"]), (["hi-IN"], ["transcribe"]))
        self.assertNotIn("keyterms", q)

    def test_audio_message(self):
        msg = json.loads(sarvam.stream_audio_message("QUJD"))
        self.assertEqual(msg, {"audio": {"data": "QUJD", "sample_rate": 16000, "encoding": "audio/wav"}})

    def test_parse_messages(self):
        parse = sarvam.parse_stream_message
        self.assertEqual(parse('{"type":"data","data":{"transcript":" mera naam "}}'), {"kind": "transcript", "text": "mera naam"})
        self.assertEqual(parse('{"type":"events","data":{"signal_type":"START_SPEECH"}}'), {"kind": "speech", "state": "start"})
        self.assertEqual(parse('{"type":"events","data":{"signal_type":"END_SPEECH"}}'), {"kind": "speech", "state": "end"})
        self.assertEqual(parse('{"type":"error","data":{"error":"x","code":"rate_limit_exceeded_error"}}')["kind"], "error")
        for junk in ("not json", "[]", "null", '{"type":"data"}', b"\xff"):
            self.assertIn(parse(junk)["kind"], {"other", "transcript"})
        self.assertEqual(parse('{"type":"data"}'), {"kind": "transcript", "text": ""})


if __name__ == "__main__":
    unittest.main()
