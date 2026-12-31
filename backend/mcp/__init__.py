"""MAINTiDOC Étape 3 — MCP maintenance server, client, and server-side security."""

from backend.mcp.client import MCPMaintenanceClient
from backend.mcp.maintenance_server import MaintenanceMCPServer
from backend.mcp.security import (
    ApprovalTokenManager,
    AuthorizationError,
    UserIdentity,
    compute_content_hash,
    compute_idempotency_key,
    resolve_user,
)
from backend.mcp.store import MaintenanceStore

__all__ = [
    "ApprovalTokenManager",
    "AuthorizationError",
    "MCPMaintenanceClient",
    "MaintenanceMCPServer",
    "MaintenanceStore",
    "UserIdentity",
    "compute_content_hash",
    "compute_idempotency_key",
    "resolve_user",
]
