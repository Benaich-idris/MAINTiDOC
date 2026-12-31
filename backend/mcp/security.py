"""Server-side RBAC, content+user-bound HMAC approval tokens, and idempotency keys.

Satisfies Étape 3 (L3.3 & L3.5) security constraints:
- Every MCP tool call is authorized server-side against a known user identity.
- Ticket creation requires an explicit human approval token bound cryptographically
  to the exact `(user_id, equipment_id, title, description)` payload.
- Tampering with ticket content or replaying another user's token is rejected.
- Duplicate submissions with the same approved payload resolve idempotently.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass
from typing import Literal

Role = Literal["viewer", "technician", "supervisor", "admin"]

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "viewer": {"read_history", "read_tickets"},
    "technician": {"read_history", "read_tickets", "draft_ticket", "create_ticket"},
    "supervisor": {"read_history", "read_tickets", "draft_ticket", "create_ticket"},
    "admin": {"read_history", "read_tickets", "draft_ticket", "create_ticket"},
}

DEFAULT_APPROVAL_TTL_SECONDS = 900  # 15 minutes


class AuthorizationError(PermissionError):
    """Raised when a user lacks permission or presents an invalid approval token."""


@dataclass(frozen=True)
class UserIdentity:
    user_id: str
    display_name: str
    role: Role
    allowed_families: tuple[str, ...] = ("motors", "pumps")

    def has_permission(self, permission: str) -> bool:
        return permission in ROLE_PERMISSIONS.get(self.role, set())


# Demo application directory of authorized identities (can be extended in Étape 4)
DEMO_USERS: dict[str, UserIdentity] = {
    "tech_alice": UserIdentity("tech_alice", "Alice (Maintenance Technician)", "technician"),
    "sup_bob": UserIdentity("sup_bob", "Bob (Maintenance Supervisor)", "supervisor"),
    "viewer_charlie": UserIdentity("viewer_charlie", "Charlie (Read-Only Auditor)", "viewer"),
    "admin_idris": UserIdentity("admin_idris", "Idris (Admin)", "admin"),
}


def resolve_user(user_id: str | None) -> UserIdentity:
    """Resolve an application user ID; reject unknown or missing identities."""
    cleaned = (user_id or "").strip()
    if not cleaned or cleaned not in DEMO_USERS:
        raise AuthorizationError(f"Unknown or unauthenticated user identity: '{cleaned or 'empty'}'.")
    return DEMO_USERS[cleaned]


def require_permission(user: UserIdentity, permission: str) -> None:
    if not user.has_permission(permission):
        raise AuthorizationError(
            f"User '{user.user_id}' (role='{user.role}') is not authorized for '{permission}'."
        )


def normalize_ticket_fields(equipment_id: str, title: str, description: str) -> tuple[str, str, str]:
    return (
        equipment_id.strip().upper(),
        " ".join(title.split()).strip(),
        " ".join(description.split()).strip(),
    )


def compute_content_hash(equipment_id: str, title: str, description: str) -> str:
    eq, t, d = normalize_ticket_fields(equipment_id, title, description)
    payload = f"{eq}\x1f{t}\x1f{d}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_idempotency_key(
    user_id: str,
    equipment_id: str,
    title: str,
    description: str,
    draft_id: str = "",
) -> str:
    eq, t, d = normalize_ticket_fields(equipment_id, title, description)
    payload = f"{user_id.strip()}\x1f{draft_id.strip()}\x1f{eq}\x1f{t}\x1f{d}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class ApprovalTokenManager:
    """Issues and verifies HMAC-SHA256 approval tokens bound to exact content and user."""

    def __init__(self, secret: str | None = None, ttl_seconds: int = DEFAULT_APPROVAL_TTL_SECONDS) -> None:
        raw_secret = secret or os.getenv("MAINTIDOC_APPROVAL_SECRET") or "maintidoc-local-dev-approval-secret"
        self._secret = raw_secret.encode("utf-8")
        self._ttl_seconds = ttl_seconds

    def _sign(self, payload_b64: str) -> str:
        return hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()

    def issue_token(
        self,
        *,
        draft_id: str,
        user_id: str,
        equipment_id: str,
        title: str,
        description: str,
        now: float | None = None,
    ) -> str:
        user = resolve_user(user_id)
        require_permission(user, "create_ticket")

        issued_at = int(now if now is not None else time.time())
        body = {
            "draft_id": draft_id.strip(),
            "user_id": user.user_id,
            "equipment_id": equipment_id.strip().upper(),
            "content_hash": compute_content_hash(equipment_id, title, description),
            "iat": issued_at,
            "exp": issued_at + self._ttl_seconds,
        }
        encoded = base64.urlsafe_b64encode(
            json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).decode("ascii")
        signature = self._sign(encoded)
        return f"{encoded}.{signature}"

    def verify_token(
        self,
        token: str,
        *,
        user_id: str,
        equipment_id: str,
        title: str,
        description: str,
        now: float | None = None,
    ) -> dict[str, object]:
        if not token or "." not in token:
            raise AuthorizationError("Missing or malformed approval token.")
        parts = token.strip().split(".", 1)
        if len(parts) != 2:
            raise AuthorizationError("Malformed approval token.")
        payload_b64, provided_sig = parts

        expected_sig = self._sign(payload_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            raise AuthorizationError("Invalid approval token signature.")

        try:
            body = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8"))
        except Exception as exc:
            raise AuthorizationError("Corrupted approval token payload.") from exc

        current_time = int(now if now is not None else time.time())
        if int(body.get("exp", 0)) < current_time:
            raise AuthorizationError("Approval token has expired. Re-approve the ticket draft.")

        if body.get("user_id") != user_id.strip():
            raise AuthorizationError(
                "Approval token is bound to a different user and cannot be reused."
            )

        expected_hash = compute_content_hash(equipment_id, title, description)
        if body.get("content_hash") != expected_hash:
            raise AuthorizationError(
                "Approval token does not match the exact ticket content (equipment, title, or description was modified)."
            )

        return body
