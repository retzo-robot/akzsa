"""Search accuracy and cost: the city check, the live-word list, the backup rule, weak-result fallback, credit limits,
and the Reply tool (web facts, no questions, owner name)."""
import json
import os
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

os.environ.setdefault("AKZSA_ENV", "development")

from app import identity, transform, websearch

try:
    from fastapi.testclient import TestClient
    import app.main as main
except ModuleNotFoundError:  # fastapi not installed in this environment
    main = None

TODAY = "29 November 2026"


class CityCheckTests(unittest.TestCase):
    def test_words_after_of_for_in_are_not_cities(self):
        for q in ("price of petrol", "weather for tomorrow", "gold rate in rupees", "petrol price for today",
                  "weather at night", "diesel price of this week"):
            self.assertIn("in Bengaluru", websearch.enrich_query(q, TODAY, "Bengaluru"), q)

    def test_a_named_place_is_kept(self):
        for q in ("petrol price in Udupi", "weather for Hubballi", "gold rate Mysuru", "weather near Sakleshpur",
                  "petrol price in India"):
            self.assertNotIn("in Bengaluru", websearch.enrich_query(q, TODAY, "Bengaluru"), q)

    def test_names_a_city(self):
        self.assertTrue(websearch.names_a_city("weather in Delhi"))
        self.assertFalse(websearch.names_a_city("weather for tomorrow"))


class LiveWordTests(unittest.TestCase):
    def test_everyday_questions_are_not_live(self):
        for q in ("iphone vs samsung", "interest rate of sbi", "python vs java", "who won the 1983 world cup",
                  "match the colours of these two shirts", "what to do today", "price of iphone 15", "heart rate while sleeping"):
            self.assertFalse(websearch.is_live(q), q)
            body = websearch.request_body(q, False)
            self.assertNotIn("time_range", body, q)
            self.assertFalse(body["include_raw_content"], q)
            self.assertEqual(websearch.cache_ttl_for(q, False), websearch.STABLE_CACHE_TTL_S, q)

    def test_real_live_questions_are_live(self):
        for q in ("india vs australia score", "ind vs aus", "live match today", "petrol price", "gold rate", "usd to inr",
                  "weather tomorrow", "bitcoin price", "nifty today", "live score csk vs mi", "today's match"):
            self.assertTrue(websearch.is_live(q), q)
            self.assertEqual(websearch.request_body(q, False)["time_range"], "week", q)

    def test_date_is_added_only_to_real_price_questions(self):
        self.assertNotIn(TODAY, websearch.enrich_query("interest rate of sbi", TODAY, "Bengaluru"))
        self.assertIn(TODAY, websearch.enrich_query("gold rate", TODAY, "Bengaluru"))
        self.assertNotIn("today today", websearch.enrich_query("gold rate today", TODAY, "Bengaluru"))


class BackupRuleTests(unittest.TestCase):
    def test_who_holds_a_post(self):
        for q in ("who is the cm of karnataka", "who is the current ceo of tata", "pm of india", "who is our governor",
                  "who won ipl", "kisne jeeta kal", "when does the new iphone release", "has openai released a new model"):
            self.assertTrue(websearch.needs_fresh_info(q), q)

    def test_writing_and_knowledge_questions_stay_off(self):
        for q in ("write a letter to the ceo of my company", "explain gravity", "what is the capital of france", "translate hello"):
            self.assertFalse(websearch.needs_fresh_info(q), q)


def row(title="Petrol price in Bengaluru", snippet="Petrol Rs 102.9 per litre in Bengaluru", date="", score="0.90", domain="goodreturns.in"):
    return {"title": title, "url": "https://" + domain + "/p", "domain": domain, "snippet": snippet, "date": date, "score": score}


class WeakResultTests(unittest.TestCase):
    Q = "petrol price in Bengaluru today " + TODAY

    def test_good_result(self):
        self.assertFalse(websearch.results_are_weak([row()], self.Q))

    def test_old_page_is_weak(self):
        old = (datetime.now(timezone.utc) - timedelta(days=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.assertTrue(websearch.results_are_weak([row(date=old)], self.Q))

    def test_off_topic_page_is_weak(self):
        self.assertTrue(websearch.results_are_weak([row(title="Best biryani", snippet="Top 10 biryani 2024 spots 5 stars")], self.Q))

    def test_low_relevance_score_is_weak(self):
        self.assertTrue(websearch.results_are_weak([row(score="0.05")], self.Q))

    def test_live_answer_without_a_number_is_weak(self):
        self.assertTrue(websearch.results_are_weak([row(snippet="Check petrol prices in Bengaluru on our site")], self.Q))

    def test_one_good_result_is_enough(self):
        old = (datetime.now(timezone.utc) - timedelta(days=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.assertFalse(websearch.results_are_weak([row(date=old), row()], self.Q))

    def test_empty_is_weak(self):
        self.assertTrue(websearch.results_are_weak([], self.Q))


class CostTests(unittest.TestCase):
    def test_depth(self):
        self.assertEqual(websearch.search_depth_for("history of the mughal empire", False), "basic")
        self.assertEqual(websearch.search_depth_for("today's cricket news", True), "basic")
        self.assertEqual(websearch.search_depth_for("petrol price", False), "advanced")
        self.assertEqual(websearch.search_depth_for("petrol price", False, downgrade=True), "basic")
        self.assertEqual(websearch.request_body("who is the cm of karnataka", False)["search_depth"], "basic")
        self.assertEqual(websearch.request_body("petrol price", False)["search_depth"], "advanced")

    def test_credits_from_usage_or_price(self):
        self.assertEqual(websearch.credits_used({"usage": {"credits": 2}}, "basic"), 2)
        self.assertEqual(websearch.credits_used({}, "advanced"), 2)
        self.assertEqual(websearch.credits_used({"usage": {"credits": "x"}}, "basic"), 1)

    def test_meter_limits_and_soft_limit(self):
        clock = {"t": 1_700_000_000.0}
        meter = websearch.CreditMeter(month_limit=10, day_limit=6, soft_ratio=0.5, clock=lambda: clock["t"])
        self.assertFalse(meter.should_downgrade())
        meter.spend(5)
        self.assertTrue(meter.should_downgrade())
        self.assertTrue(meter.can_spend(1))
        self.assertFalse(meter.can_spend(2))          # day limit 6
        clock["t"] += 86400
        self.assertTrue(meter.can_spend(2))            # a new day
        meter.spend(5)
        self.assertFalse(meter.can_spend(1))           # month limit 10
        clock["t"] += 86400 * 40
        self.assertTrue(meter.can_spend(1))            # a new month

    def test_meter_survives_a_restart_when_a_file_is_given(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "credits.json")
            websearch.CreditMeter(100, 50, path=path).spend(7)
            self.assertEqual(websearch.CreditMeter(100, 50, path=path).snapshot()["month_used"], 7)


class ReplyTextTests(unittest.TestCase):
    def test_questions_are_cut_out(self):
        self.assertEqual(identity.drop_questions("Doing good! You?"), "Doing good!")
        self.assertEqual(identity.drop_questions("Sure, 5 works. What about you?"), "Sure, 5 works.")
        self.assertEqual(identity.drop_questions("Where are you?"), "")

    def test_validate_output_respects_the_switch_and_the_owner(self):
        self.assertEqual(transform.validate_output("reply", "hi", "Fine. And you?", "", allow_questions=False), "Fine.")
        self.assertEqual(transform.validate_output("reply", "hi", "Fine. And you?", "", allow_questions=True), "Fine. And you?")
        self.assertEqual(transform.validate_output("reply", "hi", "Fine. How is he?", "ask how he is", allow_questions=False), "Fine. How is he?")
        self.assertIsNone(transform.validate_output("reply", "hi", "Where are you?", "", allow_questions=False))

    def test_payload_carries_name_and_facts(self):
        payload = transform.build_user_payload("hi", owner_name="  Arjun   K ", web_facts="Searched ...")
        self.assertEqual(payload["owner_name"], "Arjun K")
        self.assertEqual(payload["web_facts"], "Searched ...")
        self.assertNotIn("owner_name", transform.build_user_payload("hi"))

    def test_prompt_rules(self):
        prompt = transform.build_system_prompt("reply", "neutral", None, allow_questions=False)
        self.assertIn("owner_name", prompt)
        self.assertIn("web_facts", prompt)
        self.assertIn("'You?'", prompt)
        self.assertNotIn("'You?'", transform.build_system_prompt("reply", "neutral", None, allow_questions=True))


# ---- routes -------------------------------------------------------------------------------------------------------

class Resp:
    def __init__(self, status, payload):
        self.status_code, self._payload, self.text = status, payload, ""

    def json(self):
        return self._payload


def groq(text):
    return Resp(200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})


def tavily(*rows, usage=None):
    out = {"results": [{"title": r[0], "url": r[1], "content": r[2], **({"published_date": r[3]} if len(r) > 3 else {})} for r in rows]}
    if usage is not None:
        out["usage"] = {"credits": usage}
    return Resp(200, out)


class Fake:
    """Answers by URL and by the first system message; replies come from queues so a test can script a sequence."""
    calls, tavily_q, decide_q, reply_decide_q, answer_q = [], [], [], [], []

    def __init__(self, *a, **k): pass
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False

    @classmethod
    def reset(cls):
        cls.calls, cls.tavily_q, cls.decide_q, cls.reply_decide_q, cls.answer_q = [], [], [], [], []

    @staticmethod
    def _next(queue):
        return queue.pop(0) if len(queue) > 1 else queue[0]

    async def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if "tavily" in url:
            return self._next(self.tavily_q)
        first = kwargs["json"]["messages"][0]["content"]
        if first.startswith(websearch.DECIDE_MARK):
            return self._next(self.decide_q)
        if first.startswith(websearch.REPLY_DECIDE_MARK):
            return self._next(self.reply_decide_q)
        return self._next(self.answer_q)


def is_decision(call):
    return "tavily" not in call[0] and call[1]["json"]["messages"][0]["content"].startswith((websearch.DECIDE_MARK, websearch.REPLY_DECIDE_MARK))


@unittest.skipIf(main is None, "fastapi not installed")
class RouteTestCase(unittest.TestCase):
    def setUp(self):
        Fake.reset()
        Fake.answer_q = [groq("Answer.")]
        Fake.decide_q = [groq(json.dumps({"search": True, "query": "petrol price"}))]
        Fake.tavily_q = [tavily(("Petrol price today", "https://goodreturns.in/p", "Petrol Rs 102.9 per litre in Bengaluru"))]
        self.client = TestClient(main.app)
        self.patches = [patch.object(main, "GROQ_API_KEY", "g"), patch.object(main, "TAVILY_API_KEY", "t"),
                        patch.object(main, "SERVER_TOKEN", "tok"), patch.object(main, "DEFAULT_CITY", "Bengaluru"),
                        patch.object(main.httpx, "AsyncClient", Fake)]
        for p in self.patches:
            p.start()
        self.auth = {"Authorization": "Bearer tok"}

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def chat(self, text, **extra):
        return self.client.post("/v1/ai/chat", json={"web_search": True, "messages": [{"role": "user", "content": text}], **extra}, headers=self.auth)

    def tavily_calls(self):
        return [c[1]["json"] for c in Fake.calls if "tavily" in c[0]]

    def answer_calls(self):
        return [c for c in Fake.calls if "tavily" not in c[0] and not is_decision(c)]


class DecisionReliabilityTests(RouteTestCase):
    def test_decision_gets_a_real_token_budget_and_a_strict_shape(self):
        self.chat("petrol price")
        first = [c for c in Fake.calls if is_decision(c)][0][1]["json"]
        self.assertGreaterEqual(first["max_completion_tokens"], 1500)
        self.assertEqual(first["response_format"]["json_schema"]["strict"], True)

    def test_empty_decision_is_retried_once_with_more_room(self):
        Fake.decide_q = [groq(""), groq(json.dumps({"search": True, "query": "petrol price"}))]
        r = self.chat("petrol price")
        self.assertTrue(r.json()["searched"])
        decisions = [c[1]["json"] for c in Fake.calls if is_decision(c)]
        self.assertEqual(len(decisions), 2)
        self.assertGreater(decisions[1]["max_completion_tokens"], decisions[0]["max_completion_tokens"])
        self.assertNotIn("response_format", decisions[1])

    def test_two_empty_decisions_fall_back_to_the_keyword_rule(self):
        Fake.decide_q = [groq("")]
        self.assertTrue(self.chat("who is the cm of karnataka").json()["searched"])
        Fake.reset(); Fake.answer_q = [groq("Hello!")]; Fake.decide_q = [groq("")]
        self.assertFalse(self.chat("how are you").json()["searched"])


class WeakResultRouteTests(RouteTestCase):
    OLD = (datetime.now(timezone.utc) - timedelta(days=90)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def test_old_trusted_page_triggers_the_wider_search(self):
        Fake.tavily_q = [
            tavily(("Petrol price", "https://goodreturns.in/old", "Petrol Rs 99.1 per litre in Bengaluru", self.OLD)),
            tavily(("Petrol price in Bengaluru today", "https://news.example/new", "Petrol Rs 102.9 per litre in Bengaluru today")),
        ]
        data = self.chat("petrol price").json()
        bodies = self.tavily_calls()
        self.assertEqual(len(bodies), 2)
        self.assertIn("include_domains", bodies[0])
        self.assertNotIn("include_domains", bodies[1])
        self.assertEqual([s["domain"] for s in data["sources"]], ["news.example"])

    def test_good_trusted_page_stops_after_one_search(self):
        self.chat("petrol price")
        self.assertEqual(len(self.tavily_calls()), 1)

    def test_off_topic_trusted_page_triggers_the_wider_search(self):
        Fake.tavily_q = [
            tavily(("Biryani guide", "https://goodreturns.in/b", "Ten biryani places with 5 stars")),
            tavily(("Petrol price in Bengaluru", "https://news.example/new", "Petrol Rs 102.9 per litre in Bengaluru")),
        ]
        self.assertEqual([s["domain"] for s in self.chat("petrol price").json()["sources"]], ["news.example"])

    def test_if_the_wider_search_finds_nothing_the_trusted_pages_are_still_used(self):
        Fake.tavily_q = [
            tavily(("Petrol price", "https://goodreturns.in/old", "Petrol Rs 99.1 per litre in Bengaluru", self.OLD)),
            Resp(200, {"results": []}),
        ]
        data = self.chat("petrol price").json()
        self.assertTrue(data["searched"])
        self.assertEqual(data["sources"][0]["domain"], "goodreturns.in")


class CreditRouteTests(RouteTestCase):
    def test_ordinary_question_uses_basic_and_live_uses_advanced(self):
        Fake.decide_q = [groq(json.dumps({"search": True, "query": "who is the cm of karnataka"}))]
        Fake.tavily_q = [tavily(("Karnataka CM", "https://example.org/cm", "The chief minister of Karnataka is shown here"))]
        self.chat("who is the cm of karnataka")
        self.assertEqual(self.tavily_calls()[0]["search_depth"], "basic")
        self.assertEqual(main.SEARCH_CREDITS.snapshot()["month_used"], 1)
        Fake.reset(); Fake.answer_q = [groq("A")]
        Fake.decide_q = [groq(json.dumps({"search": True, "query": "petrol price"}))]
        Fake.tavily_q = [tavily(("Petrol price", "https://goodreturns.in/p", "Petrol Rs 102.9 per litre in Bengaluru"))]
        self.chat("petrol price")
        self.assertEqual(self.tavily_calls()[0]["search_depth"], "advanced")

    def test_the_cost_the_service_reports_is_counted(self):
        Fake.tavily_q = [tavily(("Petrol price", "https://goodreturns.in/p", "Petrol Rs 102.9 per litre in Bengaluru"), usage=3)]
        self.chat("petrol price")
        self.assertEqual(main.SEARCH_CREDITS.snapshot()["month_used"], 3)

    def test_low_credits_downgrade_live_searches_to_basic(self):
        with patch.object(main.SEARCH_CREDITS, "day_limit", 100_000):      # only the month is nearly used up
            main.SEARCH_CREDITS.spend(int(main.SEARCH_CREDITS.month_limit * 0.85))
            self.chat("petrol price")
        self.assertEqual(self.tavily_calls()[0]["search_depth"], "basic")

    def test_no_credits_left_means_no_search_and_a_note(self):
        main.SEARCH_CREDITS.spend(main.SEARCH_CREDITS.month_limit)
        data = self.chat("petrol price").json()
        self.assertFalse(data["searched"])
        self.assertEqual(data["search_note"], main.NOTE_SEARCH_LIMIT)
        self.assertEqual(self.tavily_calls(), [])

    def test_cached_answer_costs_nothing(self):
        self.chat("petrol price")
        used = main.SEARCH_CREDITS.snapshot()["month_used"]
        self.chat("petrol price")
        self.assertEqual(main.SEARCH_CREDITS.snapshot()["month_used"], used)
        self.assertEqual(len(self.tavily_calls()), 1)

    def test_credits_endpoint_needs_the_token(self):
        self.assertEqual(self.client.get("/v1/ai/search-credits").status_code, 401)
        self.assertIn("month_used", self.client.get("/v1/ai/search-credits", headers=self.auth).json())


class ReplyRouteTests(RouteTestCase):
    def setUp(self):
        super().setUp()
        Fake.reply_decide_q = [groq(json.dumps({"search": True, "query": "petrol price Bengaluru"}))]
        Fake.answer_q = [groq(json.dumps({"text": "Around 103 a litre."}))]

    def reply(self, text="what is the petrol price now?", **extra):
        body = {"task": "reply", "text": text, "style": "neutral", **extra}
        return self.client.post("/v1/ai/transform", json=body, headers=self.auth)

    def user_payload(self):
        return json.loads(self.answer_calls()[0][1]["json"]["messages"][1]["content"])

    def test_a_factual_question_is_searched_and_the_facts_reach_the_reply(self):
        r = self.reply()
        self.assertEqual(r.status_code, 200)
        self.assertIn("102.9", self.user_payload()["web_facts"])
        self.assertEqual(len(self.tavily_calls()), 1)

    def test_decision_sees_the_context_and_the_instruction(self):
        self.reply(context="we talked about my trip", instruction="say I will check")
        text = [c for c in Fake.calls if is_decision(c)][0][1]["json"]["messages"][1]["content"]
        self.assertIn("we talked about my trip", text)
        self.assertIn("say I will check", text)

    def test_small_talk_is_not_searched(self):
        Fake.reply_decide_q = [groq(json.dumps({"search": False, "query": ""}))]
        self.reply("hey how are you")
        self.assertEqual(self.tavily_calls(), [])
        self.assertNotIn("web_facts", self.user_payload())

    def test_app_can_switch_it_off(self):
        self.reply(web_search=False)
        self.assertEqual(self.tavily_calls(), [])
        self.assertFalse([c for c in Fake.calls if is_decision(c)])

    def test_server_switch_and_missing_key(self):
        with patch.object(main, "REPLY_WEB_SEARCH", False):
            self.reply()
        self.assertEqual(self.tavily_calls(), [])
        Fake.reset(); Fake.answer_q = [groq(json.dumps({"text": "ok"}))]
        with patch.object(main, "TAVILY_API_KEY", ""):
            self.assertEqual(self.reply().status_code, 200)
        self.assertEqual(self.tavily_calls(), [])

    def test_translate_and_rewrite_never_search(self):
        Fake.answer_q = [groq(json.dumps({"text": "Namaste"}))]
        self.client.post("/v1/ai/transform", json={"task": "translate", "text": "petrol price today", "language": "Hindi"}, headers=self.auth)
        self.assertEqual(self.tavily_calls(), [])

    def test_a_failed_lookup_still_gives_a_reply(self):
        Fake.tavily_q = [Resp(500, {})]
        r = self.reply()
        self.assertEqual(r.status_code, 200)
        self.assertNotIn("web_facts", self.user_payload())

    def test_decision_failure_uses_the_keyword_rule(self):
        Fake.reply_decide_q = [groq("")]
        self.reply("what is the petrol price today")
        self.assertEqual(len(self.tavily_calls()), 1)

    def test_owner_name_is_sent_only_for_reply(self):
        self.reply("who are you?", owner_name="Arjun")
        self.assertEqual(self.user_payload()["owner_name"], "Arjun")

    def test_questions_are_cut_by_default_and_allowed_by_switch(self):
        Fake.reply_decide_q = [groq(json.dumps({"search": False, "query": ""}))]
        Fake.answer_q = [groq(json.dumps({"text": "Doing good! You?"}))]
        self.assertEqual(self.reply("how are you").json()["text"], "Doing good!")
        with patch.object(main, "REPLY_ALLOW_QUESTIONS", True):
            Fake.answer_q = [groq(json.dumps({"text": "Doing good! You?"}))]
            self.assertEqual(self.reply("how are you").json()["text"], "Doing good! You?")


if __name__ == "__main__":
    unittest.main()
