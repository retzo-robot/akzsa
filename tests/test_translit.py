import os
import unittest

os.environ.setdefault("AKZSA_ENV", "development")

from app import translit


class TargetTests(unittest.TestCase):
    def test_accepts_codes_and_names(self):
        for raw, want in (("hi", "hi"), ("hi-IN", "hi"), ("kn_in", "kn"), ("Kannada", "kn"), ("TA", "ta"), ("or", "od"),
                          ("Odia", "od"), ("te-IN", "te")):
            self.assertEqual(translit.normalise_target(raw), want, raw)

    def test_rejects_what_sarvam_cannot_type(self):
        for raw in ("", None, "en", "hinglish", "ur", "ar", "xx", "hi-US", "kok", "sa"):
            self.assertIsNone(translit.normalise_target(raw), raw)


class InputTests(unittest.TestCase):
    def test_clean_input(self):
        self.assertEqual(translit.clean_input("  namaste\x00 "), "namaste")
        self.assertEqual(translit.clean_input("12345"), "")          # no Latin letters: nothing to transliterate
        self.assertEqual(translit.clean_input("नमस्ते"), "")
        self.assertEqual(translit.clean_input(""), "")
        self.assertEqual(len(translit.clean_input("a" * 5000)), translit.MAX_INPUT)

    def test_payload_matches_documented_example(self):
        self.assertEqual(
            translit.build_payload("namaste", "hi"),
            {"input": "namaste", "source_language_code": "en-IN", "target_language_code": "hi-IN", "numerals_format": "international"},
        )

    def test_parse(self):
        self.assertEqual(translit.parse_response({"transliterated_text": " नमस्ते "}), "नमस्ते")
        for junk in (None, [], {}, {"transliterated_text": 5}):
            self.assertEqual(translit.parse_response(junk), "")


class CacheTests(unittest.TestCase):
    def test_hit_expiry_and_eviction(self):
        now = [0.0]
        cache = translit.WordCache(ttl_s=10, max_entries=2, clock=lambda: now[0])
        k1, k2, k3 = (cache.key("hi", w) for w in ("Namaste", "kaise", "aap"))
        cache.put(k1, "नमस्ते")
        self.assertEqual(cache.get(cache.key("hi", "namaste")), "नमस्ते")     # case-insensitive key
        self.assertIsNone(cache.get(cache.key("kn", "namaste")))              # per language
        cache.put(k2, "कैसे"); cache.put(k3, "आप")
        self.assertIsNone(cache.get(k1))                                      # least recently used was evicted
        now[0] = 11
        self.assertIsNone(cache.get(k3))                                      # expired


if __name__ == "__main__":
    unittest.main()
