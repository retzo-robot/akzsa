import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import favicons  # noqa: E402

try:
    from fastapi.testclient import TestClient
    from app import main
except ModuleNotFoundError:        # FastAPI not installed: only the pure tests run
    main = None

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


class DomainTests(unittest.TestCase):
    def test_plain_site_names_are_accepted(self):
        self.assertEqual(favicons.clean_domain("WWW.Cricbuzz.com"), "cricbuzz.com")
        self.assertEqual(favicons.clean_domain("sportstar.thehindu.com"), "sportstar.thehindu.com")
        self.assertEqual(favicons.clean_domain("goodreturns.in."), "goodreturns.in")

    def test_everything_else_is_refused(self):
        for bad in ("", None, "localhost", "intranet", "192.168.1.5", "10.0.0.1", "::1", "[::1]", "127.0.0.1",
                    "a.local", "router.lan", "x.internal", "https://a.com", "a.com/x", "a.com:8080", "a b.com",
                    "user@a.com", "bücher.de", "a" * 200 + ".com", "-a.com", "a-.com", "a.c0m", "a..com"):
            self.assertIsNone(favicons.clean_domain(bad), bad)


class SniffTests(unittest.TestCase):
    def test_real_pictures_are_recognised(self):
        self.assertEqual(favicons.sniff(PNG), "image/png")
        self.assertEqual(favicons.sniff(b"\xff\xd8\xff" + b"\x00" * 30), "image/jpeg")
        self.assertEqual(favicons.sniff(b"GIF89a" + b"\x00" * 30), "image/gif")
        self.assertEqual(favicons.sniff(b"\x00\x00\x01\x00" + b"\x00" * 30), "image/x-icon")
        self.assertEqual(favicons.sniff(b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * 30), "image/webp")

    def test_scripts_html_svg_and_huge_files_are_refused(self):
        for bad in (b"", b"<svg xmlns='http://www.w3.org/2000/svg'><script>x</script></svg>", b"<html>not found</html>" * 4,
                    PNG + b"\x00" * favicons.MAX_ICON_BYTES):
            self.assertIsNone(favicons.sniff(bad))


class CacheTests(unittest.TestCase):
    def test_icons_live_a_day_misses_an_hour(self):
        t = [0.0]
        cache = favicons.IconCache(clock=lambda: t[0])
        cache.put("a.com", (PNG, "image/png"))
        cache.put("b.com", None)
        t[0] = 3601
        self.assertEqual(cache.get("a.com"), (True, (PNG, "image/png")))
        self.assertEqual(cache.get("b.com"), (False, None))
        t[0] = 86401
        self.assertEqual(cache.get("a.com"), (False, None))

    def test_cache_is_bounded(self):
        cache = favicons.IconCache(max_entries=3)
        for i in range(10):
            cache.put(f"s{i}.com", None)
        self.assertLessEqual(len(cache._items), 3)


class FakeResponse:
    def __init__(self, status_code, content=b""):
        self.status_code, self.content = status_code, content


class FakeAsyncClient:
    result, calls = None, []

    def __init__(self, *a, **k): pass
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False

    async def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@unittest.skipIf(main is None, "fastapi not installed")
class RouteTests(unittest.TestCase):
    def setUp(self):
        FakeAsyncClient.calls, FakeAsyncClient.result = [], FakeResponse(200, PNG)
        main.FAVICON_CACHE.clear()
        self.client = TestClient(main.app)
        self.patches = [patch.object(main, "SERVER_TOKEN", "tok"), patch.object(main.httpx, "AsyncClient", FakeAsyncClient)]
        for p in self.patches: p.start()
        self.auth = {"Authorization": "Bearer tok"}

    def tearDown(self):
        for p in self.patches: p.stop()

    def get(self, domain, headers=None):
        return self.client.get("/v1/ai/favicon", params={"domain": domain}, headers=self.auth if headers is None else headers)

    def test_returns_the_picture_and_asks_the_service_only_for_the_site_name(self):
        r = self.get("www.Cricbuzz.com")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "image/png")
        self.assertEqual(r.content, PNG)
        self.assertEqual(r.headers["x-content-type-options"], "nosniff")
        url, kw = FakeAsyncClient.calls[0]
        self.assertEqual(kw["params"]["domain"], "cricbuzz.com")
        self.assertEqual(set(kw["params"]), {"domain", "sz"})

    def test_second_request_uses_the_cache(self):
        self.get("cricbuzz.com")
        self.get("cricbuzz.com")
        self.assertEqual(len(FakeAsyncClient.calls), 1)

    def test_needs_the_token(self):
        self.assertEqual(self.get("cricbuzz.com", headers={}).status_code, 401)
        self.assertEqual(FakeAsyncClient.calls, [])

    def test_bad_names_never_reach_the_service(self):
        for bad in ("localhost", "127.0.0.1", "a.com/x", "10.0.0.1", "x.local"):
            self.assertEqual(self.get(bad).status_code, 400, bad)
        self.assertEqual(FakeAsyncClient.calls, [])

    def test_no_icon_is_404_and_remembered(self):
        FakeAsyncClient.result = FakeResponse(404, PNG)
        self.assertEqual(self.get("nofavicon.com").status_code, 404)
        self.assertEqual(self.get("nofavicon.com").status_code, 404)
        self.assertEqual(len(FakeAsyncClient.calls), 1)

    def test_non_picture_reply_is_404(self):
        FakeAsyncClient.result = FakeResponse(200, b"<html>Not a picture at all, sorry</html>")
        self.assertEqual(self.get("weird.com").status_code, 404)

    def test_service_trouble_is_an_error_and_not_remembered(self):
        import httpx
        FakeAsyncClient.result = httpx.ConnectTimeout("slow")
        self.assertEqual(self.get("slow.com").status_code, 504)
        FakeAsyncClient.result = FakeResponse(200, PNG)
        self.assertEqual(self.get("slow.com").status_code, 200)


if __name__ == "__main__":
    unittest.main()
