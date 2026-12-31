"""MAINTiDOC Étape 3 (L3.1 / L3.4 / L3.5) — LangGraph human-in-the-loop ticket workflow.

State-transition graph:
    START
      -> authorize_and_fetch_context  (MCP get_equipment_history + get_open_tickets)
      -> draft_ticket                 (generate ticket draft + content_hash)
      -> [INTERRUPT BEFORE execute_create_ticket — explicit human approval required]
      -> execute_create_ticket        (verify decision & content-bound HMAC token -> MCP create_ticket)
      -> END

No ticket is ever created before explicit human approval bound to the exact
draft content and authenticated user identity.
"""

from __future__ import annotations

import uuid
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from backend.mcp.client import MCPMaintenanceClient
from backend.mcp.maintenance_server import MaintenanceMCPServer
from backend.mcp.security import (
    ApprovalTokenManager,
    AuthorizationError,
    compute_content_hash,
    normalize_ticket_fields,
    require_permission,
    resolve_user,
)


class TicketWorkflowState(TypedDict, total=False):
    draft_id: str
    user_id: str
    equipment_id: str
    issue_summary: str
    rag_context: str
    equipment: dict[str, Any]
    history: list[dict[str, Any]]
    open_tickets: list[dict[str, Any]]
    draft_title: str
    draft_description: str
    content_hash: str
    status: Literal["awaiting_approval", "created", "cancelled"]
    approval_decision: Literal["approved", "cancelled"]
    approver_user_id: str
    approval_token: str
    ticket_result: dict[str, Any]


class MaintenanceTicketWorkflow:
    """LangGraph workflow orchestrating MCP lookups, ticket drafting, and human approval."""

    def __init__(
        self,
        *,
        mcp_client: MCPMaintenanceClient | None = None,
        token_manager: ApprovalTokenManager | None = None,
    ) -> None:
        if mcp_client is None:
            server = MaintenanceMCPServer(token_manager=token_manager)
            self.token_manager = server.token_manager
            self.mcp_client = MCPMaintenanceClient(server=server, transport="inprocess")
            self.mcp_client.initialize()
        else:
            self.mcp_client = mcp_client
            if token_manager is not None:
                self.token_manager = token_manager
            elif mcp_client._server is not None:
                self.token_manager = mcp_client._server.token_manager
            else:
                self.token_manager = ApprovalTokenManager()

        self._checkpointer = MemorySaver()
        self._graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(TicketWorkflowState)
        builder.add_node("authorize_and_fetch_context", self._node_fetch_context)
        builder.add_node("draft_ticket", self._node_draft_ticket)
        builder.add_node("execute_create_ticket", self._node_execute_create_ticket)

        builder.add_edge(START, "authorize_and_fetch_context")
        builder.add_edge("authorize_and_fetch_context", "draft_ticket")
        builder.add_edge("draft_ticket", "execute_create_ticket")
        builder.add_edge("execute_create_ticket", END)

        return builder.compile(
            checkpointer=self._checkpointer,
            interrupt_before=["execute_create_ticket"],
        )

    def _node_fetch_context(self, state: TicketWorkflowState) -> TicketWorkflowState:
        user = resolve_user(state["user_id"])
        require_permission(user, "draft_ticket")

        equipment_id = state["equipment_id"].strip().upper()
        history_res = self.mcp_client.get_equipment_history(equipment_id, user_id=user.user_id)
        open_res = self.mcp_client.get_open_tickets(equipment_id, user_id=user.user_id)

        return {
            "equipment_id": equipment_id,
            "equipment": history_res["equipment"],
            "history": history_res["history"],
            "open_tickets": open_res["open_tickets"],
        }

    def _node_draft_ticket(self, state: TicketWorkflowState) -> TicketWorkflowState:
        equipment = state["equipment"]
        equipment_id = state["equipment_id"]
        issue = " ".join(state["issue_summary"].split()).strip()
        if len(issue) < 5:
            raise ValueError("Issue summary must contain at least 5 characters.")

        manufacturer = equipment.get("manufacturer", "")
        model = equipment.get("model", "")
        title = f"[{equipment_id}] {issue[:72]}"

        history = state.get("history") or []
        open_tickets = state.get("open_tickets") or []
        recent_note = (
            f"Latest history ({history[0]['event_date']}): {history[0]['summary']}"
            if history
            else "No prior maintenance history recorded."
        )
        open_note = (
            f"Currently open tickets: {len(open_tickets)} ({', '.join(t['ticket_id'] for t in open_tickets[:3])})."
            if open_tickets
            else "No currently open tickets on this equipment."
        )
        rag_note = (
            f" Documentary reference: {' '.join(state['rag_context'].split()).strip()}"
            if state.get("rag_context", "").strip()
            else ""
        )

        description = (
            f"Equipment: {equipment_id} ({manufacturer} {model}, {equipment.get('location', 'unknown location')}). "
            f"Reported issue: {issue}. {recent_note} {open_note}{rag_note} "
            "Safety reminder: isolate energy sources and verify procedures in the official manual."
        )

        eq_norm, title_norm, desc_norm = normalize_ticket_fields(equipment_id, title, description)
        content_hash = compute_content_hash(eq_norm, title_norm, desc_norm)

        return {
            "equipment_id": eq_norm,
            "draft_title": title_norm,
            "draft_description": desc_norm,
            "content_hash": content_hash,
            "status": "awaiting_approval",
        }

    def _node_execute_create_ticket(self, state: TicketWorkflowState) -> TicketWorkflowState:
        decision = state.get("approval_decision")
        if decision == "cancelled":
            return {"status": "cancelled", "ticket_result": {"cancelled": True}}

        if decision != "approved":
            raise AuthorizationError("Explicit human approval is required before creating a ticket.")

        approver_id = state.get("approver_user_id", "")
        token = state.get("approval_token", "")
        result = self.mcp_client.create_ticket(
            equipment_id=state["equipment_id"],
            title=state["draft_title"],
            description=state["draft_description"],
            approval_token=token,
            user_id=approver_id,
        )
        return {
            "status": "created",
            "ticket_result": result,
        }

    def propose_ticket_draft(
        self,
        *,
        user_id: str,
        equipment_id: str,
        issue_summary: str,
        rag_context: str = "",
        draft_id: str | None = None,
    ) -> dict[str, Any]:
        """Run graph up to the human-approval interrupt; never creates a ticket."""
        resolved_draft_id = draft_id or f"DRAFT-{uuid.uuid4().hex[:12].upper()}"
        config = {"configurable": {"thread_id": resolved_draft_id}}
        self._graph.invoke(
            {
                "draft_id": resolved_draft_id,
                "user_id": user_id,
                "equipment_id": equipment_id,
                "issue_summary": issue_summary,
                "rag_context": rag_context,
            },
            config=config,
        )
        snapshot = self._graph.get_state(config)
        values = dict(snapshot.values)
        values["interrupted_before"] = list(snapshot.next)
        return values

    def get_draft_state(self, draft_id: str) -> dict[str, Any]:
        config = {"configurable": {"thread_id": draft_id}}
        snapshot = self._graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise KeyError(f"Ticket draft '{draft_id}' not found.")
        values = dict(snapshot.values)
        values["interrupted_before"] = list(snapshot.next)
        return values

    def approve_draft(
        self,
        *,
        draft_id: str,
        user_id: str,
        expected_content_hash: str,
    ) -> dict[str, Any]:
        """Verify exact content + user authorization, issue bound token, and resume graph."""
        user = resolve_user(user_id)
        require_permission(user, "create_ticket")

        config = {"configurable": {"thread_id": draft_id}}
        snapshot = self._graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise KeyError(f"Ticket draft '{draft_id}' not found.")

        values = dict(snapshot.values)
        if values.get("status") == "cancelled":
            raise ValueError(f"Draft '{draft_id}' was already cancelled.")

        if values.get("content_hash") != expected_content_hash.strip():
            raise AuthorizationError(
                "Provided content_hash does not match the frozen ticket draft. "
                "Re-read the draft before approving."
            )

        # Idempotent replay if already created
        if values.get("status") == "created" and values.get("ticket_result"):
            replay = dict(values["ticket_result"])
            replay["created"] = False
            replay["idempotent_replay"] = True
            return {**values, "ticket_result": replay}

        token = self.token_manager.issue_token(
            draft_id=draft_id,
            user_id=user.user_id,
            equipment_id=values["equipment_id"],
            title=values["draft_title"],
            description=values["draft_description"],
        )

        self._graph.update_state(
            config,
            {
                "approval_decision": "approved",
                "approver_user_id": user.user_id,
                "approval_token": token,
            },
        )
        self._graph.invoke(None, config=config)
        final_snapshot = self._graph.get_state(config)
        final_values = dict(final_snapshot.values)
        final_values["interrupted_before"] = list(final_snapshot.next)
        return final_values

    def cancel_draft(self, *, draft_id: str, user_id: str) -> dict[str, Any]:
        """Cancel a pending ticket draft and resume cleanly without calling create_ticket."""
        user = resolve_user(user_id)
        require_permission(user, "draft_ticket")

        config = {"configurable": {"thread_id": draft_id}}
        snapshot = self._graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise KeyError(f"Ticket draft '{draft_id}' not found.")

        values = dict(snapshot.values)
        if values.get("status") == "created":
            raise ValueError(f"Draft '{draft_id}' has already been created as a ticket.")

        self._graph.update_state(
            config,
            {
                "approval_decision": "cancelled",
                "approver_user_id": user.user_id,
            },
        )
        self._graph.invoke(None, config=config)
        final_snapshot = self._graph.get_state(config)
        final_values = dict(final_snapshot.values)
        final_values["interrupted_before"] = list(final_snapshot.next)
        return final_values
