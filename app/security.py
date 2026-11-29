"""Passwords, login tokens, reset codes and input validation for accounts. Pure functions, no network.

Passwords use scrypt from the standard library (OWASP-listed parameters: N=2^15, r=8, p=3, about 32 MiB), so there is no
extra dependency. Memory is the limit on a small instance, so only a few hashes run at once (AKZSA_MAX_PASSWORD_HASHES).
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from typing import Iterator, Optional, Tuple

import jwt

JWT_ISSUER = "akzsa"
JWT_AUDIENCE = "akzsa-app"

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2 ** 15, 8, 3
_HASH_SLOTS = threading.BoundedSemaphore(max(1, int(os.getenv("AKZSA_MAX_PASSWORD_HASHES", "2"))))

PASSWORD_MIN, PASSWORD_MAX = 8, 128
_COMMON_PASSWORDS = frozenset(
    "password password1 passw0rd 12345678 123456789 1234567890 qwertyui qwerty123 qwertyuiop 11111111 00000000 "
    "iloveyou admin123 welcome1 abc12345 letmein1 india123 password123 akzsa123".split()
)


class HashBusy(RuntimeError):
    """Too many password hashes already running; the caller should answer 503 and let the app retry."""


# ---------- passwords ----------

def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


@contextlib.contextmanager
def _hash_slot() -> Iterator[None]:
    if not _HASH_SLOTS.acquire(timeout=8):
        raise HashBusy("The server is busy. Please try again in a moment.")
    try:
        yield
    finally:
        _HASH_SLOTS.release()


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    with _hash_slot():
        return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32, maxmem=256 * n * r)


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = _scrypt(password, salt, _SCRYPT_N, _SCRYPT_R, _SCRYPT_P)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, expected = stored.split("$")
        if scheme != "scrypt":
            return False
        digest = _scrypt(password, base64.b64decode(salt), int(n), int(r), int(p))
        return hmac.compare_digest(digest, base64.b64decode(expected))
    except HashBusy:
        raise
    except Exception:
        return False


_dummy: Optional[str] = None


def dummy_hash() -> str:
    """Verified against when the account does not exist, so a missing account costs the same time as a wrong password."""
    global _dummy
    if _dummy is None:
        _dummy = hash_password("not-a-real-password-" + secrets.token_hex(8))
    return _dummy


def validate_password(password: str) -> None:
    if not isinstance(password, str) or len(password) < PASSWORD_MIN:
        raise ValueError(f"Use at least {PASSWORD_MIN} characters for your password.")
    if len(password) > PASSWORD_MAX:
        raise ValueError(f"Use at most {PASSWORD_MAX} characters for your password.")
    if password.lower() in _COMMON_PASSWORDS or len(set(password)) < 3:
        raise ValueError("That password is too easy to guess. Choose a different one.")


# ---------- login tokens ----------

def jwt_secret() -> str:
    return os.getenv("AKZSA_JWT_SECRET", "").strip()


def jwt_configured() -> bool:
    return len(jwt_secret()) >= 32


def access_ttl_s() -> int:
    return max(60, int(os.getenv("AKZSA_ACCESS_TTL_MIN", "60")) * 60)


def refresh_ttl_s() -> int:
    return max(3600, int(os.getenv("AKZSA_REFRESH_TTL_DAYS", "60")) * 86400)


def create_access_token(user_id: str) -> Tuple[str, int]:
    """Returns (token, seconds until it expires)."""
    now = int(time.time())
    ttl = access_ttl_s()
    claims = {"sub": user_id, "iat": now, "exp": now + ttl, "iss": JWT_ISSUER, "aud": JWT_AUDIENCE, "typ": "access"}
    return jwt.encode(claims, jwt_secret(), algorithm="HS256"), ttl


def decode_access_token(token: str) -> str:
    """Returns the user id, or raises jwt.InvalidTokenError (expired, tampered, wrong type...)."""
    claims = jwt.decode(
        token,
        jwt_secret(),
        algorithms=["HS256"],  # pinned: never trust the algorithm named in the token
        audience=JWT_AUDIENCE,
        issuer=JWT_ISSUER,
        options={"require": ["exp", "iat", "sub"]},
    )
    if claims.get("typ") != "access" or not isinstance(claims.get("sub"), str):
        raise jwt.InvalidTokenError("Not an access token.")
    return claims["sub"]


def user_id_from_header(authorization: str) -> Optional[str]:
    """User id for a valid 'Bearer <login token>' header, otherwise None. Never raises."""
    if not jwt_configured():
        return None
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    try:
        return decode_access_token(token.strip())
    except Exception:
        return None


def new_refresh_token() -> str:
    return secrets.token_urlsafe(48)


def hash_token(token: str) -> str:
    """Refresh tokens are random, so a plain SHA-256 is enough; the database never holds a usable token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# ---------- reset codes ----------

def new_reset_code() -> str:
    return f"{secrets.randbelow(1_000_000):06d}"


def hash_reset_code(user_id: str, code: str) -> str:
    return hmac.new(jwt_secret().encode("utf-8"), f"reset:{user_id}:{code}".encode("utf-8"), hashlib.sha256).hexdigest()


# ---------- input validation ----------

_EMAIL = re.compile(
    r"^[a-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}@[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$"
)


def normalize_email(raw: str) -> str:
    email = (raw or "").strip().lower()
    if len(email) > 254 or ".." in email or not _EMAIL.match(email):
        raise ValueError("Enter a valid email address.")
    return email


def normalize_phone(raw: str, default_country: str = "91") -> str:
    """E.164 text such as +919876543210. A bare 10-digit number is read as Indian. The number is not verified by SMS."""
    problem = "Enter a valid phone number, for example +91 98765 43210."
    text = re.sub(r"[\s\-().]", "", (raw or "").strip())
    if text.startswith("00"):
        text = "+" + text[2:]
    if text.startswith("+"):
        digits = text[1:]
        if not digits.isdigit() or not 8 <= len(digits) <= 15 or digits[0] == "0":
            raise ValueError(problem)
        if digits.startswith("91") and not re.fullmatch(r"91[6-9]\d{9}", digits):
            raise ValueError(problem)
        return "+" + digits
    if not text.isdigit():
        raise ValueError(problem)
    if len(text) == 11 and text.startswith("0"):
        text = text[1:]
    if len(text) == 12 and text.startswith(default_country):
        text = text[len(default_country):]
    if default_country == "91" and re.fullmatch(r"[6-9]\d{9}", text):
        return "+91" + text
    raise ValueError(problem)


def clean_name(raw: Optional[str]) -> str:
    name = " ".join((raw or "").split())
    if len(name) > 80:
        raise ValueError("Use 80 characters or fewer for your name.")
    return name
