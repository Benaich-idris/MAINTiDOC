"""End-to-end tests for MAINTiDOC Étape 3 (L3.1 / L3.4 / L3.5) LangGraph ticket workflow."""

from __future__ import annotations

import unittest

from backend.agents.ticket_workflow import MaintenanceTicketWorkflow
from backend.mcp.client import MCPMaintenanceClient
from backend.mcp.maintenance_server import MaintenanceMCPServer
from backend.mcp.security import ApprovalTokenManager, AuthorizationError
from backend.mcp.store import MaintenanceStore


class TestTicketWorkflow(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MaintenanceStore(":memory:")
        self.tokens = ApprovalTokenManager(secret="workflow-test-secret", ttl_seconds=300)
        self.server = MaintenanceMCPServer(store=self.store, token_manager=self.tokens)
        self.client = MCPMaintenanceClient(server=self.server, transport="inprocess")
        self.client.initialize()
        self.workflow = MaintenanceTicketWorkflow(
            mcp_client=self.client,
            token_manager=self.tokens,
        )

    def tearDown(self) -> None:
        self.store.close()

    def test_propose_interrupts_before_creation_and_approves_cleanly(self) -> None:
        before_tickets = self.client.get_open_tickets("PUMP-CR15-01", user_id="tech_alice")["open_ticket_count"]

        draft = self.workflow.propose_ticket_draft(
            user_id="tech_alice",
            equipment_id="PUMP-CR15-01",
            issue_summary="Mechanical seal weeping during shift inspection",
            rag_context="Grundfos CR manual p.30 recommends inspecting shaft seal.",
        )

        self.assertEqual(draft["status"], "awaiting_approval")
        self.assertEqual(draft["interrupted_before"], ["execute_create_ticket"])
        self.assertGreaterEqual(len(draft["history"]), 2)
        self.assertTrue(draft["content_hash"])

        # Confirm NO ticket was created before explicit human approval
        mid_tickets = self.client.get_open_tickets("PUMP-CR15-01", user_id="tech_alice")["open_ticket_count"]
        self.assertEqual(mid_tickets, before_tickets)

        # Wrong content hash must be rejected
        with self.assertRaises(AuthorizationError):
            self.workflow.approve_draft(
                draft_id=draft["draft_id"],
                user_id="tech_alice",
                expected_content_hash="0" * 64,
            )

        # Viewer must be rejected from approving
        with self.assertRaises(AuthorizationError):
            self.workflow.approve_draft(
                draft_id=draft["draft_id"],
                user_id="viewer_charlie",
                expected_content_hash=draft["content_hash"],
            )

        # Explicit approval by authorized technician creates the ticket
        approved = self.workflow.approve_draft(
            draft_id=draft["draft_id"],
            user_id="tech_alice",
            expected_content_hash=draft["content_hash"],
        )
        self.assertEqual(approved["status"], "created")
        self.assertTrue(approved["ticket_result"]["created"])
        ticket_id = approved["ticket_result"]["ticket"]["ticket_id"]

        after_tickets = self.client.get_open_tickets("PUMP-CR15-01", user_id="tech_alice")["open_ticket_count"]
        self.assertEqual(after_tickets, before_tickets + 1)

        # Re-approving the same draft is idempotent (no duplicate)
        replay = self.workflow.approve_draft(
            draft_id=draft["draft_id"],
            user_id="tech_alice",
            expected_content_hash=draft["content_hash"],
        )
        self.assertTrue(replay["ticket_result"]["idempotent_replay"])
        self.assertEqual(replay["ticket_result"]["ticket"]["ticket_id"], ticket_id)
        final_tickets = self.client.get_open_tickets("PUMP-CR15-01", user_id="tech_alice")["open_ticket_count"]
        self.assertEqual(final_tickets, before_tickets + 1)

    def test_cancel_draft_never_creates_ticket(self) -> None:
        before_tickets = self.client.get_open_tickets("MOTOR-ABB-M3BP-01", user_id="tech_alice")["open_ticket_count"]

        draft = self.workflow.propose_ticket_draft(
            user_id="tech_alice",
            equipment_id="MOTOR-ABB-M3BP-01",
            issue_summary="False alarm vibration sensor check",
        )
        cancelled = self.workflow.cancel_draft(draft_id=draft["draft_id"], user_id="tech_alice")
        self.assertEqual(cancelled["status"], "cancelled")

        after_tickets = self.client.get_open_tickets("MOTOR-ABB-M3BP-01", user_id="tech_alice")["open_ticket_count"]
        self.assertEqual(after_tickets, before_tickets)

    def test_viewer_cannot_draft_ticket(self) -> None:
        with self.assertRaises(AuthorizationError):
            self.workflow.propose_ticket_draft(
                user_id="viewer_charlie",
                equipment_id="PUMP-CR15-01",
                issue_summary="Unauthorized draft attempt",
            )


if __name__ == "__main__":
    unittest.main()
