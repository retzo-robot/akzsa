"""Several API keys per provider, rotated automatically.

Put comma-separated keys in the usual variable, e.g. GROQ_API_KEY=key1,key2,key3. The app code keeps using the
first key; when a request carrying it goes out through httpx, this module sends it with the next healthy key and
retries with another one if that key is rate limited, out of credit or rejected. Keys are never logged.
"""
from __future__ import annotations

import logging
import time

import httpx

log = logging.getLogger("akzsa.keys")
SWITCH = {401: 3600, 402: 3600, 403: 600, 429: 60, 432: 3600, 433: 3600}  # status -> rest in seconds


class Pool:
    def __init__(self, name: str, keys: list[str]):
        self.name, self.keys = name, keys
        self.until = {k: 0.0 for k in keys}

    def order(self) -> list[str]:
        """Healthy keys in the listed order; if all are resting, only the one that recovers first."""
        now = time.monotonic()
        ready = [k for k in self.keys if self.until[k] <= now]
        return ready or [min(self.keys, key=self.until.__getitem__)]

    def rest(self, key: str, response: httpx.Response) -> None:
        seconds = SWITCH[response.status_code]
        try:
            seconds = max(1.0, float(response.headers.get("retry-after", seconds)))
        except ValueError:
            pass
        self.until[key] = time.monotonic() + seconds
        log.warning("%s key #%d resting %.0fs (HTTP %d)", self.name, self.keys.index(key) + 1, seconds,
                    response.status_code)


_pools: dict[str, Pool] = {}  # first key -> pool


def register(name: str, raw: str) -> str:
    """Parses 'k1,k2,...' and returns the first key (or '')."""
    keys = list(dict.fromkeys(k.strip() for k in raw.split(",") if k.strip()))
    if len(keys) > 1:
        _pools[keys[0]] = Pool(name, keys)
    return keys[0] if keys else ""


def current(first: str) -> str:
    """Key to use for connections that do not go through httpx (the live dictation socket)."""
    pool = _pools.get(first)
    return pool.order()[0] if pool else first


def _find(request: httpx.Request):
    for first, pool in _pools.items():
        for header, prefix in (("authorization", "Bearer "), ("api-subscription-key", "")):
            if request.headers.get(header) == prefix + first:
                return pool, lambda k, h=header, p=prefix: request.headers.__setitem__(h, p + k)
        if request.url.params.get("api_key") == first:
            return pool, lambda k: setattr(request, "url", request.url.copy_set_param("api_key", k))
    return None, None


_original_send = httpx.AsyncClient.send


async def _send(client, request, **kwargs):
    pool, use = _find(request)
    if pool is None:
        return await _original_send(client, request, **kwargs)
    await request.aread()  # makes uploads (audio) replayable
    keys = pool.order()
    for index, key in enumerate(keys):
        use(key)
        response = await _original_send(client, request, **kwargs)
        if response.status_code not in SWITCH:
            return response
        pool.rest(key, response)
        if index < len(keys) - 1:
            await response.aclose()
    return response


httpx.AsyncClient.send = _send
