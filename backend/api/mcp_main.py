"""MAINTiDOC Étape 3 (L3.6) — FastAPI routes for MCP history, open tickets & HITL ticket approval.

Mounted into ``backend.api.document_ask_main:app`` so the single FastAPI server
serves RAG, VLM photo analysis, and MCP maintenance ticket workflows together.
"""

from __future__ import annotations

from threading import Lock
from typing import Any

from fastapi import APIRouter, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from backend.agents.ticket_workflow import MaintenanceTicketWorkflow
from backend.mcp.client import MCPToolError
from backend.mcp.security import AuthorizationError, DEMO_USERS, resolve_user
from backend.security.identities import (
    PromptInjectionError,
    RateLimitError,
    RateLimiter,
    audit_log,
    check_prompt_injection,
    resolve_messaging_identity,
)

router = APIRouter(prefix="/mcp", tags=["MCP Maintenance & Human Approval"])

_workflow: MaintenanceTicketWorkflow | None = None
_workflow_lock = Lock()
_rate_limiter = RateLimiter(max_calls=60, window_seconds=60.0)


def get_ticket_workflow() -> MaintenanceTicketWorkflow:
    global _workflow
    with _workflow_lock:
        if _workflow is None:
            _workflow = MaintenanceTicketWorkflow()
        return _workflow


class TicketDraftRequest(BaseModel):
    equipment_id: str = Field(..., min_length=2, max_length=64)
    issue_summary: str = Field(..., min_length=5, max_length=1000)
    rag_context: str = Field(default="", max_length=2000)
    user_id: str | None = None


class TicketApproveRequest(BaseModel):
    content_hash: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    user_id: str | None = None


class TicketCancelRequest(BaseModel):
    user_id: str | None = None


def _resolve_caller(
    body_user_id: str | None,
    header_user_id: str | None,
    telegram_user_id: str | None = None,
) -> str:
    if telegram_user_id and telegram_user_id.strip():
        identity = resolve_messaging_identity("telegram", telegram_user_id)
        return identity.user_id
    return (header_user_id or body_user_id or "").strip()


@router.get("/whoami", summary="Resolve authenticated identity and permissions (supports X-Telegram-User-Id)")
async def whoami(
    user_id: str | None = None,
    x_user_id: str | None = Header(default=None),
    x_telegram_user_id: str | None = Header(default=None),
) -> dict[str, Any]:
    try:
        caller = _resolve_caller(user_id, x_user_id, x_telegram_user_id)
        identity = resolve_user(caller)
        audit_log(user_id=identity.user_id, action="whoami", outcome="allowed")
        return {
            "user_id": identity.user_id,
            "display_name": identity.display_name,
            "role": identity.role,
            "allowed_families": list(identity.allowed_families),
        }
    except AuthorizationError as exc:
        audit_log(user_id=str(x_telegram_user_id or x_user_id or user_id or ""), action="whoami", outcome="denied", detail=str(exc))
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.get("/users", summary="List demo application identities and roles")
async def list_demo_users() -> dict[str, Any]:
    return {
        "users": [
            {
                "user_id": u.user_id,
                "display_name": u.display_name,
                "role": u.role,
            }
            for u in DEMO_USERS.values()
        ]
    }


@router.get("/equipment", summary="List registered maintenance equipment")
async def list_equipment() -> dict[str, Any]:
    wf = get_ticket_workflow()
    store = wf.mcp_client._server.store  # type: ignore[union-attr]
    return {"equipment": await run_in_threadpool(store.list_equipment)}


@router.get("/equipment/{equipment_id}/history", summary="Query MCP equipment maintenance history")
async def get_equipment_history(
    equipment_id: str,
    user_id: str | None = None,
    x_user_id: str | None = Header(default=None),
    x_telegram_user_id: str | None = Header(default=None),
) -> dict[str, Any]:
    wf = get_ticket_workflow()
    try:
        caller = _resolve_caller(user_id, x_user_id, x_telegram_user_id)
        _rate_limiter.check(caller or "anon")
        res = await run_in_threadpool(
            wf.mcp_client.get_equipment_history,
            equipment_id,
            user_id=caller,
        )
        audit_log(user_id=caller, action="get_equipment_history", outcome="allowed", detail=equipment_id)
        return res
    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except AuthorizationError as exc:
        audit_log(user_id=str(x_telegram_user_id or x_user_id or user_id or ""), action="get_equipment_history", outcome="denied", detail=str(exc))
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except MCPToolError as exc:
        code = 404 if exc.error_code == "not_found" else 422
        raise HTTPException(status_code=code, detail=exc.detail) from exc


@router.get("/equipment/{equipment_id}/tickets", summary="Query MCP open tickets for an equipment")
async def get_open_tickets(
    equipment_id: str,
    user_id: str | None = None,
    x_user_id: str | None = Header(default=None),
    x_telegram_user_id: str | None = Header(default=None),
) -> dict[str, Any]:
    wf = get_ticket_workflow()
    try:
        caller = _resolve_caller(user_id, x_user_id, x_telegram_user_id)
        _rate_limiter.check(caller or "anon")
        res = await run_in_threadpool(
            wf.mcp_client.get_open_tickets,
            equipment_id,
            user_id=caller,
        )
        audit_log(user_id=caller, action="get_open_tickets", outcome="allowed", detail=equipment_id)
        return res
    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except AuthorizationError as exc:
        audit_log(user_id=str(x_telegram_user_id or x_user_id or user_id or ""), action="get_open_tickets", outcome="denied", detail=str(exc))
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except MCPToolError as exc:
        code = 404 if exc.error_code == "not_found" else 422
        raise HTTPException(status_code=code, detail=exc.detail) from exc


@router.post("/tickets/draft", summary="Propose a ticket draft (pauses at LangGraph approval interrupt)")
async def draft_ticket(
    request: TicketDraftRequest,
    x_user_id: str | None = Header(default=None),
    x_telegram_user_id: str | None = Header(default=None),
) -> dict[str, Any]:
    wf = get_ticket_workflow()
    try:
        caller = _resolve_caller(request.user_id, x_user_id, x_telegram_user_id)
        _rate_limiter.check(caller or "anon")
        check_prompt_injection(request.issue_summary)
        res = await run_in_threadpool(
            wf.propose_ticket_draft,
            user_id=caller,
            equipment_id=request.equipment_id,
            issue_summary=request.issue_summary,
            rag_context=request.rag_context,
        )
        audit_log(user_id=caller, action="draft_ticket", outcome="allowed", detail=res["draft_id"])
        return res
    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except PromptInjectionError as exc:
        audit_log(user_id=str(x_telegram_user_id or x_user_id or request.user_id or ""), action="draft_ticket", outcome="blocked_injection")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AuthorizationError as exc:
        audit_log(user_id=str(x_telegram_user_id or x_user_id or request.user_id or ""), action="draft_ticket", outcome="denied", detail=str(exc))
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except MCPToolError as exc:
        code = 404 if exc.error_code == "not_found" else 422
        raise HTTPException(status_code=code, detail=exc.detail) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/tickets/{draft_id}/approve", summary="Approve exact ticket draft and create via MCP")
async def approve_ticket(
    draft_id: str,
    request: TicketApproveRequest,
    x_user_id: str | None = Header(default=None),
    x_telegram_user_id: str | None = Header(default=None),
) -> dict[str, Any]:
    wf = get_ticket_workflow()
    try:
        caller = _resolve_caller(request.user_id, x_user_id, x_telegram_user_id)
        _rate_limiter.check(caller or "anon")
        res = await run_in_threadpool(
            wf.approve_draft,
            draft_id=draft_id,
            user_id=caller,
            expected_content_hash=request.content_hash,
        )
        audit_log(user_id=caller, action="approve_ticket", outcome="allowed", detail=draft_id)
        return res
    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except AuthorizationError as exc:
        audit_log(user_id=str(x_telegram_user_id or x_user_id or request.user_id or ""), action="approve_ticket", outcome="denied", detail=str(exc))
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/tickets/{draft_id}/cancel", summary="Cancel a pending ticket draft")
async def cancel_ticket(
    draft_id: str,
    request: TicketCancelRequest,
    x_user_id: str | None = Header(default=None),
    x_telegram_user_id: str | None = Header(default=None),
) -> dict[str, Any]:
    wf = get_ticket_workflow()
    try:
        caller = _resolve_caller(request.user_id, x_user_id, x_telegram_user_id)
        _rate_limiter.check(caller or "anon")
        res = await run_in_threadpool(
            wf.cancel_draft,
            draft_id=draft_id,
            user_id=caller,
        )
        audit_log(user_id=caller, action="cancel_ticket", outcome="allowed", detail=draft_id)
        return res
    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except AuthorizationError as exc:
        audit_log(user_id=str(x_telegram_user_id or x_user_id or request.user_id or ""), action="cancel_ticket", outcome="denied", detail=str(exc))
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
