"""HTTP-level checks for /v1/auth/*, the login-token check on the existing routes, and /v1/admin/push."""
import os
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

import app.main as main
from app import auth_routes, mail, push, security
from app import db as dbmod
from app.db import Database

SECRET = "x" * 48
ADMIN_KEY = "k" * 30


class AuthRoutesTests(unittest.TestCase):
    def setUp(self):
        self.patches = [
            patch.dict(os.environ, {"AKZSA_JWT_SECRET": SECRET, "GOOGLE_WEB_CLIENT_ID": "web-id.apps.googleusercontent.com",
                                    "AKZSA_ADMIN_KEY": ADMIN_KEY, "RESEND_API_KEY": "", "FIREBASE_APP_ID": ""}),
            patch.object(security, "_SCRYPT_N", 2 ** 10),   # fast hashing for tests
            patch.object(main, "SERVER_TOKEN", ""),
        ]
        for p in self.patches:
            p.start()
        self.database = Database(sqlite_path=":memory:")
        dbmod.set_database(self.database)
        auth_routes.reset_limiters()
        self.sent = []
        self.mail = patch.object(mail, "send_email", side_effect=lambda to, subject, html, text: self.sent.append((to, subject, text)) or True)
        self.mail.start()
        self.client = TestClient(main.app)

    def tearDown(self):
        self.mail.stop()
        dbmod.set_database(None)
        self.database.close()
        push.set_client(None)
        for p in reversed(self.patches):
            p.stop()

    def signup(self, email="asha@example.com", password="correct-horse-9"):
        r = self.client.post("/v1/auth/signup", json={"email": email, "password": password, "name": "Asha Rao", "phone": "9876543210"})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    @staticmethod
    def bearer(session):
        return {"Authorization": f"Bearer {session['access_token']}"}

    def test_config_is_public_and_tells_the_app_what_it_needs(self):
        r = self.client.get("/v1/auth/config")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["google_web_client_id"], "web-id.apps.googleusercontent.com")
        self.assertTrue(body["accounts_enabled"])
        self.assertIsNone(body["firebase"])           # not configured in this test
        self.assertEqual(body["password_min_length"], 8)

    def test_signup_me_login_and_bad_tokens(self):
        session = self.signup()
        me = self.client.get("/v1/auth/me", headers=self.bearer(session))
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.json()["user"]["email"], "asha@example.com")
        self.assertEqual(self.client.get("/v1/auth/me").status_code, 401)
        self.assertEqual(self.client.get("/v1/auth/me", headers={"Authorization": "Bearer nonsense"}).status_code, 401)
        self.assertEqual(self.client.post("/v1/auth/login", json={"email": "asha@example.com", "password": "wrong-password"}).status_code, 401)
        ok = self.client.post("/v1/auth/login", json={"email": "ASHA@example.com", "password": "correct-horse-9"})
        self.assertEqual(ok.status_code, 200)
        dup = self.client.post("/v1/auth/signup", json={"email": "asha@example.com", "password": "correct-horse-9", "phone": "9876543210"})
        self.assertEqual(dup.status_code, 409)
        weak = self.client.post("/v1/auth/signup", json={"email": "b@example.com", "password": "short", "phone": "9876543210"})
        self.assertEqual(weak.status_code, 400)

    def test_refresh_and_logout(self):
        session = self.signup()
        new = self.client.post("/v1/auth/refresh", json={"refresh_token": session["refresh_token"]})
        self.assertEqual(new.status_code, 200)
        self.assertEqual(self.client.post("/v1/auth/refresh", json={"refresh_token": session["refresh_token"]}).status_code, 401)
        out = self.client.post("/v1/auth/logout", json={"refresh_token": new.json()["refresh_token"]})
        self.assertEqual(out.status_code, 200)
        self.assertEqual(self.client.post("/v1/auth/refresh", json={"refresh_token": new.json()["refresh_token"]}).status_code, 401)

    def test_forgot_password_never_reveals_whether_an_account_exists(self):
        self.signup()
        known = self.client.post("/v1/auth/forgot", json={"email": "asha@example.com"})
        unknown = self.client.post("/v1/auth/forgot", json={"email": "nobody@example.com"})
        self.assertEqual((known.status_code, unknown.status_code), (200, 200))
        self.assertEqual(known.json(), unknown.json())
        self.assertEqual([to for to, _, _ in self.sent], ["asha@example.com"])   # only the real account got an email
        self.assertEqual(self.client.post("/v1/auth/forgot", json={"email": "not-an-email"}).status_code, 400)

    def test_full_reset_flow(self):
        session = self.signup()
        self.client.post("/v1/auth/forgot", json={"email": "asha@example.com"})
        code = re.search(r"is (\d{6})\.", self.sent[0][2]).group(1)
        wrong = self.client.post("/v1/auth/reset", json={"email": "asha@example.com", "code": "000000" if code != "000000" else "111111",
                                                          "new_password": "brand-new-pass-7"})
        self.assertEqual(wrong.status_code, 400)
        done = self.client.post("/v1/auth/reset", json={"email": "asha@example.com", "code": code, "new_password": "brand-new-pass-7"})
        self.assertEqual(done.status_code, 200, done.text)
        self.assertEqual(self.sent[-1][1], "Your AKZSA password was changed")
        self.assertEqual(self.client.post("/v1/auth/login", json={"email": "asha@example.com", "password": "correct-horse-9"}).status_code, 401)
        self.assertEqual(self.client.post("/v1/auth/login", json={"email": "asha@example.com", "password": "brand-new-pass-7"}).status_code, 200)
        self.assertEqual(self.client.post("/v1/auth/refresh", json={"refresh_token": session["refresh_token"]}).status_code, 401)

    def test_login_is_rate_limited_per_email(self):
        for _ in range(10):
            self.client.post("/v1/auth/login", json={"email": "asha@example.com", "password": "wrong-password"})
        r = self.client.post("/v1/auth/login", json={"email": "asha@example.com", "password": "wrong-password"})
        self.assertEqual(r.status_code, 429)
        self.assertIn("retry-after", {k.lower() for k in r.headers})

    def test_profile_devices_and_account_deletion(self):
        session = self.signup()
        h = self.bearer(session)
        patched = self.client.patch("/v1/auth/me", json={"name": "Asha R"}, headers=h)
        self.assertEqual(patched.json()["user"]["name"], "Asha R")
        self.assertEqual(self.client.post("/v1/auth/devices", json={"fcm_token": "t" * 40}, headers=h).status_code, 200)
        self.assertEqual(self.client.post("/v1/auth/devices", json={"fcm_token": "t" * 40}).status_code, 401)
        self.assertEqual(self.client.post("/v1/auth/devices/unregister", json={"fcm_token": "t" * 40}, headers=h).status_code, 200)
        self.assertEqual(self.client.delete("/v1/auth/me", headers=h).status_code, 200)
        self.assertEqual(self.client.get("/v1/auth/me", headers=h).status_code, 401)
        self.assertEqual(self.client.post("/v1/auth/login", json={"email": "asha@example.com", "password": "correct-horse-9"}).status_code, 401)

    def test_existing_routes_need_a_login_token_now(self):
        body = {"transcript": "new paragraph"}
        self.assertEqual(self.client.post("/v1/commands/interpret", json=body).status_code, 401)
        self.assertEqual(self.client.post("/v1/commands/interpret", json=body, headers={"Authorization": "Bearer nonsense"}).status_code, 401)
        session = self.signup()
        self.assertNotEqual(self.client.post("/v1/commands/interpret", json=body, headers=self.bearer(session)).status_code, 401)

    def test_legacy_server_token_still_works_only_when_set(self):
        body = {"transcript": "new paragraph"}
        with patch.object(main, "SERVER_TOKEN", "legacy-token"):
            self.assertNotEqual(self.client.post("/v1/commands/interpret", json=body, headers={"Authorization": "Bearer legacy-token"}).status_code, 401)
            self.assertEqual(self.client.post("/v1/commands/interpret", json=body, headers={"Authorization": "Bearer other"}).status_code, 401)
        self.assertEqual(self.client.post("/v1/commands/interpret", json=body, headers={"Authorization": "Bearer legacy-token"}).status_code, 401)

    def test_health_reports_accounts(self):
        body = self.client.get("/health").json()
        self.assertTrue(body["accounts_configured"])
        self.assertTrue(body["authentication_configured"])

    def test_admin_push_is_locked_down(self):
        payload = {"email": "asha@example.com", "title": "Hi", "body": "There"}
        self.assertEqual(self.client.post("/v1/admin/push", json=payload).status_code, 401)
        self.assertEqual(self.client.post("/v1/admin/push", json=payload, headers={"X-Admin-Key": "wrong"}).status_code, 401)
        push.set_client(push.FcmClient(None))   # push not configured
        self.assertEqual(self.client.post("/v1/admin/push", json=payload, headers={"X-Admin-Key": ADMIN_KEY}).status_code, 503)
        with patch.dict(os.environ, {"AKZSA_ADMIN_KEY": ""}):
            self.assertEqual(self.client.post("/v1/admin/push", json=payload, headers={"X-Admin-Key": ADMIN_KEY}).status_code, 404)

    def test_accounts_off_without_a_jwt_secret(self):
        with patch.dict(os.environ, {"AKZSA_JWT_SECRET": ""}):
            self.assertEqual(self.client.post("/v1/auth/login", json={"email": "a@b.co", "password": "x"}).status_code, 503)
            self.assertFalse(self.client.get("/v1/auth/config").json()["accounts_enabled"])


if __name__ == "__main__":
    unittest.main()
