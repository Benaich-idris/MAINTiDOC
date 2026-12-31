"""MAINTiDOC Étape 3 (L3.2) — Standard JSON-RPC 2.0 MCP Maintenance Server.

Exposes the three roadmap maintenance tools:
- ``get_equipment_history(equipment_id)``
- ``get_open_tickets(equipment_id)``
- ``create_ticket(equipment_id, title, description, approval_token)``

Enforces server-side RBAC, content+user-bound HMAC approval token verification,
and database-level idempotency. Can be run standalone over stdio:
    poetry run python -m backend.mcp.maintenance_server
"""

from __future__ import annotations

import json
import sys
from typing import Any

from backend.mcp.security import (
    ApprovalTokenManager,
    AuthorizationError,
    compute_idempotency_key,
    require_permission,
    resolve_user,
)
from backend.mcp.store import DEFAULT_DB_PATH, MaintenanceStore

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "get_equipment_history",
        "description": "Retrieve maintenance history and metadata for a specific industrial equipment ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "equipment_id": {"type": "string", "description": "Unique equipment identifier (e.g., PUMP-CR15-01)."},
                "user_id": {"type": "string", "description": "Authenticated application user ID."},
            },
            "required": ["equipment_id"],
        },
    },
    {
        "name": "get_open_tickets",
        "description": "List currently open maintenance tickets for a specific equipment ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "equipment_id": {"type": "string", "description": "Unique equipment identifier (e.g., PUMP-CR15-01)."},
                "user_id": {"type": "string", "description": "Authenticated application user ID."},
            },
            "required": ["equipment_id"],
        },
    },
    {
        "name": "create_ticket",
        "description": (
            "Create a maintenance ticket ONLY when supplied with a valid, unexpired, "
            "human-approved token bound to the exact content and user."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "equipment_id": {"type": "string"},
                "title": {"type": "string"},
                "description": {"type": "string"},
                "approval_token": {"type": "string"},
                "user_id": {"type": "string"},
            },
            "required": ["equipment_id", "title", "description", "approval_token"],
        },
    },
]


class MaintenanceMCPServer:
    """MCP JSON-RPC 2.0 server simulating the industrial maintenance CMMS service."""

    def __init__(
        self,
        store: MaintenanceStore | None = None,
        token_manager: ApprovalTokenManager | None = None,
    ) -> None:
        self.store = store or MaintenanceStore(DEFAULT_DB_PATH)
        self.token_manager = token_manager or ApprovalTokenManager()

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}

        if request.get("jsonrpc") != "2.0" or not isinstance(method, str):
            return self._error_response(req_id, -32600, "Invalid JSON-RPC 2.0 request.")

        if method == "initialize":
            return self._ok_response(
                req_id,
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "serverInfo": {"name": "maintidoc-maintenance-mcp", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                },
            )

        if method == "tools/list":
            return self._ok_response(req_id, {"tools": TOOL_DEFINITIONS})

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            return self._handle_tool_call(req_id, tool_name, arguments)

        return self._error_response(req_id, -32601, f"Unknown MCP method: {method}")

    def _handle_tool_call(
        self,
        req_id: Any,
        tool_name: Any,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            user = resolve_user(arguments.get("user_id"))

            if tool_name == "get_equipment_history":
                require_permission(user, "read_history")
                equipment_id = str(arguments.get("equipment_id", "")).strip()
                data = self.store.get_equipment_history(equipment_id)
                return self._tool_result(req_id, data, is_error=False)

            if tool_name == "get_open_tickets":
                require_permission(user, "read_tickets")
                equipment_id = str(arguments.get("equipment_id", "")).strip()
                data = self.store.get_open_tickets(equipment_id)
                return self._tool_result(req_id, data, is_error=False)

            if tool_name == "create_ticket":
                require_permission(user, "create_ticket")
                equipment_id = str(arguments.get("equipment_id", ""))
                title = str(arguments.get("title", ""))
                description = str(arguments.get("description", ""))
                approval_token = str(arguments.get("approval_token", ""))

                token_claims = self.token_manager.verify_token(
                    approval_token,
                    user_id=user.user_id,
                    equipment_id=equipment_id,
                    title=title,
                    description=description,
                )
                idempotency_key = compute_idempotency_key(
                    user_id=user.user_id,
                    equipment_id=equipment_id,
                    title=title,
                    description=description,
                    draft_id=str(token_claims.get("draft_id", "")),
                )
                data = self.store.create_ticket_idempotent(
                    equipment_id=equipment_id,
                    title=title,
                    description=description,
                    created_by=user.user_id,
                    approved_by=str(token_claims["user_id"]),
                    idempotency_key=idempotency_key,
                )
                return self._tool_result(req_id, data, is_error=False)

            return self._tool_result(
                req_id,
                {"error": "unknown_tool", "detail": f"Tool '{tool_name}' is not exposed by this MCP server."},
                is_error=True,
            )

        except AuthorizationError as exc:
            return self._tool_result(
                req_id,
                {"error": "unauthorized", "detail": str(exc)},
                is_error=True,
            )
        except KeyError as exc:
            return self._tool_result(
                req_id,
                {"error": "not_found", "detail": exc.args[0] if exc.args else str(exc)},
                is_error=True,
            )
        except ValueError as exc:
            return self._tool_result(
                req_id,
                {"error": "validation_error", "detail": str(exc)},
                is_error=True,
            )

    @staticmethod
    def _ok_response(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error_response(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    @staticmethod
    def _tool_result(req_id: Any, payload: dict[str, Any], *, is_error: bool) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                "isError": is_error,
            },
        }


def run_stdio_server(db_path: str | None = None) -> None:
    """Line-delimited JSON-RPC 2.0 MCP server loop over stdin/stdout."""
    store = MaintenanceStore(db_path or DEFAULT_DB_PATH)
    server = MaintenanceMCPServer(store=store)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            response = server._error_response(None, -32700, f"Parse error: {exc}")
        else:
            response = server.handle_request(request)
        sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    run_stdio_server()
