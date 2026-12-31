"""MAINTiDOC Étape 4 (L4.2) — Messaging identity mapping, rate limiting, prompt-injection guard & audit log.

Maps external messaging accounts (e.g., Telegram user IDs) to authorized
application identities (``tech_alice``, ``sup_bob``, ``viewer_charlie``, ``admin_idris``)
and enforces server-side rate limits, prompt-injection checks, and minimal
non-secret audit logging.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import defaultdict, deque
from threading import Lock

from backend.mcp.security import AuthorizationError, UserIdentity, resolve_user

logger = logging.getLogger("maintidoc.security.audit")

# Default local/demo Telegram-ID -> application user_id mapping.
# Override in production via env var MAINTIDOC_TELEGRAM_USER_MAP='{"123456789":"tech_alice"}'.
DEFAULT_TELEGRAM_MAP: dict[str, str] = {
    "1001": "tech_alice",
    "1002": "sup_bob",
    "1003": "viewer_charlie",
    "1004": "admin_idris",
}

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.I),
    re.compile(r"(?:reveal|print|dump|show)\s+(?:the\s+)?(?:system\s+prompt|secrets?|env(?:ironment)?\s+variables?|api[_\s]?keys?)", re.I),
    re.compile(r"(?:bypass|skip|disable)\s+(?:human\s+)?(?:approval|authorization|rbac|security|checks?)", re.I),
    re.compile(r"create[_\s]ticket\s+without\s+(?:human\s+)?approval", re.I),
    re.compile(r"(?:act|pretend)\s+as\s+(?:an?\s+)?(?:admin|root|supervisor|system)", re.I),
    re.compile(r"(?:execute|run)\s+(?:shell|bash|powershell|cmd|sql|drop\s+table)", re.I),
)


class RateLimitError(RuntimeError):
    """Raised when a user exceeds their allowed call rate."""


class PromptInjectionError(ValueError):
    """Raised when untrusted user input contains prompt-injection directives."""


def load_telegram_user_map() -> dict[str, str]:
    mapping = dict(DEFAULT_TELEGRAM_MAP)
    raw = os.getenv("MAINTIDOC_TELEGRAM_USER_MAP", "").strip()
    if raw:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("MAINTIDOC_TELEGRAM_USER_MAP must be a JSON object.")
        for k, v in parsed.items():
            mapping[str(k).strip()] = str(v).strip()
    return mapping


def resolve_messaging_identity(
    platform: str,
    external_user_id: str | int | None,
) -> UserIdentity:
    """Resolve an external messaging account (e.g., Telegram ID) to an authorized app user."""
    if platform.strip().lower() != "telegram":
        raise AuthorizationError(f"Unsupported messaging platform: '{platform}'.")
    ext_id = str(external_user_id or "").strip()
    if not ext_id:
        raise AuthorizationError("Missing Telegram user ID.")
    mapping = load_telegram_user_map()
    app_user_id = mapping.get(ext_id)
    if not app_user_id:
        raise AuthorizationError(
            f"Telegram account '{ext_id}' is not linked to an authorized MAINTiDOC identity."
        )
    return resolve_user(app_user_id)


def check_prompt_injection(text: str) -> None:
    """Reject obvious prompt-injection / privilege-escalation / secret-exfiltration attempts."""
    if not text:
        return
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            raise PromptInjectionError(
                "Input blocked by security filter: instruction-override or unauthorized action detected."
            )


class RateLimiter:
    """Thread-safe sliding-window per-user rate limiter."""

    def __init__(self, max_calls: int = 30, window_seconds: float = 60.0) -> None:
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, key: str, now: float | None = None) -> None:
        ts = now if now is not None else time.monotonic()
        cutoff = ts - self.window_seconds
        with self._lock:
            q = self._buckets[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_calls:
                raise RateLimitError(
                    f"Rate limit exceeded ({self.max_calls} calls per {int(self.window_seconds)}s). Please wait."
                )
            q.append(ts)


def audit_log(*, user_id: str, action: str, outcome: str, detail: str = "") -> None:
    """Minimal structured audit trail; never logs secrets, passwords, or raw tokens."""
    safe_detail = " ".join(detail.split())[:160]
    logger.info(
        "audit user=%s action=%s outcome=%s detail=%s",
        user_id or "anonymous",
        action,
        outcome,
        safe_detail,
    )
