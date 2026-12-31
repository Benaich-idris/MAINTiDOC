"""MAINTiDOC Étape 3 (L3.3) — Integrated MCP Client.

Communicates with ``MaintenanceMCPServer`` using standard MCP JSON-RPC 2.0
messages over either:
- In-process dispatch (fast, ideal for FastAPI/LangGraph and unit tests), or
- Subprocess stdio transport (``transport="stdio"``) launching
  ``python -m backend.mcp.maintenance_server``.
"""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
from typing import Any

from backend.mcp.maintenance_server import MaintenanceMCPServer
from backend.mcp.security import AuthorizationError


class MCPToolError(RuntimeError):
    """Raised when an MCP tool call returns ``isError: true``."""

    def __init__(self, error_code: str, detail: str) -> None:
        super().__init__(detail)
        self.error_code = error_code
        self.detail = detail


class MCPMaintenanceClient:
    """Typed MCP JSON-RPC 2.0 client for MAINTiDOC maintenance tools."""

    def __init__(
        self,
        *,
        server: MaintenanceMCPServer | None = None,
        transport: str = "inprocess",
        python_executable: str | None = None,
    ) -> None:
        if transport not in {"inprocess", "stdio"}:
            raise ValueError("transport must be 'inprocess' or 'stdio'")
        self.transport = transport
        self._server = server or (MaintenanceMCPServer() if transport == "inprocess" else None)
        self._python = python_executable or sys.executable
        self._proc: subprocess.Popen[str] | None = None
        self._id_counter = itertools.count(1)

    def __enter__(self) -> MCPMaintenanceClient:
        if self.transport == "stdio":
            self._start_subprocess()
        self.initialize()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _start_subprocess(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            [self._python, "-m", "backend.mcp.maintenance_server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
                self._proc.wait(timeout=5)
            finally:
                for stream in (self._proc.stdout, self._proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                self._proc = None

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = {
            "jsonrpc": "2.0",
            "id": next(self._id_counter),
            "method": method,
            "params": params or {},
        }
        if self.transport == "inprocess":
            assert self._server is not None
            response = self._server.handle_request(payload)
        else:
            if self._proc is None or self._proc.poll() is not None:
                self._start_subprocess()
            assert self._proc is not None and self._proc.stdin and self._proc.stdout
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            raw_line = self._proc.stdout.readline()
            if not raw_line:
                stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"MCP stdio server closed unexpectedly: {stderr_out}")
            response = json.loads(raw_line)

        if "error" in response:
            err = response["error"]
            raise RuntimeError(f"MCP RPC error {err.get('code')}: {err.get('message')}")
        return response["result"]

    def initialize(self) -> dict[str, Any]:
        return self._rpc("initialize")

    def list_tools(self) -> list[dict[str, Any]]:
        result = self._rpc("tools/list")
        return result.get("tools", [])

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = self._rpc("tools/call", {"name": name, "arguments": arguments})
        content = result.get("content") or []
        text = content[0].get("text", "{}") if content else "{}"
        parsed = json.loads(text)
        if result.get("isError"):
            error_code = str(parsed.get("error", "tool_error"))
            detail = str(parsed.get("detail", "MCP tool call failed."))
            if error_code == "unauthorized":
                raise AuthorizationError(detail)
            raise MCPToolError(error_code, detail)
        return parsed

    def get_equipment_history(self, equipment_id: str, *, user_id: str) -> dict[str, Any]:
        return self.call_tool(
            "get_equipment_history",
            {"equipment_id": equipment_id, "user_id": user_id},
        )

    def get_open_tickets(self, equipment_id: str, *, user_id: str) -> dict[str, Any]:
        return self.call_tool(
            "get_open_tickets",
            {"equipment_id": equipment_id, "user_id": user_id},
        )

    def create_ticket(
        self,
        *,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        user_id: str,
    ) -> dict[str, Any]:
        return self.call_tool(
            "create_ticket",
            {
                "equipment_id": equipment_id,
                "title": title,
                "description": description,
                "approval_token": approval_token,
                "user_id": user_id,
            },
        )
