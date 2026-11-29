"""Site icons (favicons) for the Chat's source chips.

Pure helpers, no network and no FastAPI here, so they are easy to test:
  * clean_domain()  - only a plain public site name is ever accepted (never an IP, a port, a path or a local name).
  * sniff()         - the bytes must really be a small PNG / JPEG / GIF / ICO / WebP picture. SVG is refused on purpose
                      (it can carry script).
  * IconCache       - icons are kept for a day, "no icon" answers for an hour, so a site is looked up rarely.

The phone asks the AKZSA server for the icon and the server asks the icon service, so the phone never contacts a third
party and the service only ever sees a site name, never the person's question.
"""
from __future__ import annotations

import ipaddress
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Optional, Tuple

UPSTREAM_URL = "https://www.google.com/s2/favicons"
ICON_SIZE = 64
MAX_ICON_BYTES = 64 * 1024
MAX_DOMAIN_CHARS = 100
CACHE_TTL_S = 24 * 3600.0
MISS_TTL_S = 3600.0
CACHE_MAX_ENTRIES = 400

_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_TLD_RE = re.compile(r"^[a-z]{2,24}$")
_BLOCKED_SUFFIXES = (".local", ".localhost", ".internal", ".lan", ".home", ".corp", ".intranet", ".test", ".invalid", ".example")


def clean_domain(value: Any) -> Optional[str]:
    """'WWW.Cricbuzz.com' -> 'cricbuzz.com'. None for anything that is not a plain public site name."""
    host = str(value or "").strip().lower()
    if not host or len(host) > MAX_DOMAIN_CHARS or not host.isascii():
        return None
    if host.startswith("www."):
        host = host[4:]
    if host.endswith("."):
        host = host[:-1]
    if "." not in host or host.endswith(_BLOCKED_SUFFIXES) or host == "localhost":
        return None
    try:
        ipaddress.ip_address(host)
        return None                      # an IP address is never a site name
    except ValueError:
        pass
    labels = host.split(".")
    if not all(_LABEL_RE.match(label) for label in labels) or not _TLD_RE.match(labels[-1]):
        return None
    return host


def sniff(data: bytes) -> Optional[str]:
    """The picture type from the file's first bytes, or None when it is not a small safe picture."""
    if not data or len(data) < 16 or len(data) > MAX_ICON_BYTES:
        return None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"\x00\x00\x01\x00"):
        return "image/x-icon"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


class IconCache:
    """In-memory cache of icons. A stored value of None means 'this site has no icon' (kept for less time)."""

    def __init__(self, max_entries: int = CACHE_MAX_ENTRIES, clock: Callable[[], float] = time.monotonic):
        self.max_entries, self._clock = max_entries, clock
        self._items: "OrderedDict[str, Tuple[float, float, Optional[Tuple[bytes, str]]]]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, domain: str) -> Tuple[bool, Optional[Tuple[bytes, str]]]:
        """(found, icon). found=False means 'not cached, ask the service'."""
        with self._lock:
            entry = self._items.get(domain)
            if entry is None:
                return False, None
            stamp, ttl, value = entry
            if self._clock() - stamp > ttl:
                del self._items[domain]
                return False, None
            self._items.move_to_end(domain)
            return True, value

    def put(self, domain: str, icon: Optional[Tuple[bytes, str]]) -> None:
        ttl = CACHE_TTL_S if icon is not None else MISS_TTL_S
        with self._lock:
            self._items[domain] = (self._clock(), ttl, icon)
            self._items.move_to_end(domain)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
