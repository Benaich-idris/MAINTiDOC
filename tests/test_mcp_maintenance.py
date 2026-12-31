"""Unit and stdio integration tests for MAINTiDOC Étape 3 (L3.2 & L3.3) MCP server/client."""

from __future__ import annotations

import unittest

from backend.mcp.client import MCPMaintenanceClient, MCPToolError
from backend.mcp.maintenance_server import MaintenanceMCPServer
from backend.mcp.security import ApprovalTokenManager, AuthorizationError
from backend.mcp.store import MaintenanceStore


class TestMCPMaintenance(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MaintenanceStore(":memory:")
        self.tokens = ApprovalTokenManager(secret="unit-test-secret", ttl_seconds=300)
        self.server = MaintenanceMCPServer(store=self.store, token_manager=self.tokens)
        self.client = MCPMaintenanceClient(server=self.server, transport="inprocess")
        self.client.initialize()

    def tearDown(self) -> None:
        self.store.close()

    def test_tools_list_exposes_three_roadmap_tools(self) -> None:
        names = {t["name"] for t in self.client.list_tools()}
        self.assertEqual(
            names,
            {"get_equipment_history", "get_open_tickets", "create_ticket"},
        )

    def test_read_history_and_open_tickets(self) -> None:
        hist = self.client.get_equipment_history("PUMP-CR15-01", user_id="viewer_charlie")
        self.assertEqual(hist["equipment"]["manufacturer"], "Grundfos")
        self.assertGreaterEqual(hist["history_count"], 2)

        tickets = self.client.get_open_tickets("PUMP-CR15-01", user_id="viewer_charlie")
        self.assertGreaterEqual(tickets["open_ticket_count"], 1)

    def test_unknown_equipment_raises_not_found(self) -> None:
        with self.assertRaises(MCPToolError) as ctx:
            self.client.get_equipment_history("UNKNOWN-999", user_id="tech_alice")
        self.assertEqual(ctx.exception.error_code, "not_found")

    def test_viewer_cannot_create_ticket(self) -> None:
        with self.assertRaises(AuthorizationError):
            self.client.create_ticket(
                equipment_id="PUMP-CR15-01",
                title="Unauthorized attempt",
                description="Viewer should never be allowed to create tickets.",
                approval_token="fake.token",
                user_id="viewer_charlie",
            )

    def test_create_ticket_blocks_missing_tampered_and_wrong_user_tokens(self) -> None:
        token = self.tokens.issue_token(
            draft_id="DRAFT-1",
            user_id="tech_alice",
            equipment_id="PUMP-CR15-01",
            title="Inspect shaft seal leakage",
            description="Leakage observed around Grundfos CR 15-4 shaft seal; inspect per manual p.30.",
        )

        # Missing token
        with self.assertRaises(AuthorizationError):
            self.client.create_ticket(
                equipment_id="PUMP-CR15-01",
                title="Inspect shaft seal leakage",
                description="Leakage observed around Grundfos CR 15-4 shaft seal; inspect per manual p.30.",
                approval_token="",
                user_id="tech_alice",
            )

        # Content tampering after approval
        with self.assertRaises(AuthorizationError):
            self.client.create_ticket(
                equipment_id="PUMP-CR15-01",
                title="Inspect shaft seal leakage (TAMPERED)",
                description="Leakage observed around Grundfos CR 15-4 shaft seal; inspect per manual p.30.",
                approval_token=token,
                user_id="tech_alice",
            )

        # Wrong user attempting to replay tech_alice's token
        with self.assertRaises(AuthorizationError):
            self.client.create_ticket(
                equipment_id="PUMP-CR15-01",
                title="Inspect shaft seal leakage",
                description="Leakage observed around Grundfos CR 15-4 shaft seal; inspect per manual p.30.",
                approval_token=token,
                user_id="sup_bob",
            )

    def test_create_ticket_succeeds_and_is_idempotent(self) -> None:
        token = self.tokens.issue_token(
            draft_id="DRAFT-42",
            user_id="tech_alice",
            equipment_id="MOTOR-ABB-M3BP-01",
            title="Check NDE bearing vibration",
            description="Inspect NDE bearing and shaft alignment per ABB manual page 26.",
        )

        first = self.client.create_ticket(
            equipment_id="MOTOR-ABB-M3BP-01",
            title="Check NDE bearing vibration",
            description="Inspect NDE bearing and shaft alignment per ABB manual page 26.",
            approval_token=token,
            user_id="tech_alice",
        )
        self.assertTrue(first["created"])
        self.assertFalse(first["idempotent_replay"])
        ticket_id = first["ticket"]["ticket_id"]

        # Exact replay returns the same ticket without creating a duplicate
        second = self.client.create_ticket(
            equipment_id="MOTOR-ABB-M3BP-01",
            title="Check NDE bearing vibration",
            description="Inspect NDE bearing and shaft alignment per ABB manual page 26.",
            approval_token=token,
            user_id="tech_alice",
        )
        self.assertFalse(second["created"])
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(second["ticket"]["ticket_id"], ticket_id)

    def test_stdio_subprocess_jsonrpc_roundtrip(self) -> None:
        with MCPMaintenanceClient(transport="stdio") as stdio_client:
            tools = stdio_client.list_tools()
            self.assertEqual(len(tools), 3)
            hist = stdio_client.get_equipment_history("MOTOR-ABB-M3BP-01", user_id="tech_alice")
            self.assertEqual(hist["equipment"]["manufacturer"], "ABB")


if __name__ == "__main__":
    unittest.main()
