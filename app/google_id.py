"""Verifies the Google ID token the app gets from 'Continue with Google'.

Checks the signature against Google's published keys (cached for an hour), the audience (your Web client ID), the issuer,
the expiry and that Google verified the email address.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import jwt

GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
_ISSUERS = {"https://accounts.google.com", "accounts.google.com"}

_jwk_client: Optional[jwt.PyJWKClient] = None


class GoogleTokenError(Exception):
    """The message is safe to show to the person."""


def _signing_key(id_token: str) -> Any:
    global _jwk_client
    if _jwk_client is None:
        _jwk_client = jwt.PyJWKClient(GOOGLE_JWKS_URL, cache_jwk_set=True, lifespan=3600)
    return _jwk_client.get_signing_key_from_jwt(id_token).key


def verify_google_id_token(
    id_token: str, audiences: List[str], key_getter: Optional[Callable[[str], Any]] = None
) -> Dict[str, str]:
    """Returns {"sub", "email", "name"} or raises GoogleTokenError. `key_getter` is for tests."""
    if not audiences:
        raise GoogleTokenError("Google sign-in is not configured on the server.")
    failed = GoogleTokenError("Google sign-in failed. Please try again.")
    try:
        key = (key_getter or _signing_key)(id_token)
        claims = jwt.decode(
            id_token,
            key,
            algorithms=["RS256"],
            audience=audiences,
            options={"require": ["exp", "iat", "sub", "aud", "iss"]},
            leeway=10,
        )
    except Exception as error:  # bad signature, expired, wrong audience, key fetch failed...
        raise failed from error
    if claims.get("iss") not in _ISSUERS:
        raise failed
    email = str(claims.get("email") or "").strip().lower()
    if not email or claims.get("email_verified") not in (True, "true"):
        raise GoogleTokenError("Your Google email address is not verified.")
    return {"sub": str(claims["sub"]), "email": email, "name": " ".join(str(claims.get("name") or "").split())[:80]}
