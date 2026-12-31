"""MAINTiDOC Étape 4 (L4.1 & L4.2) — Operational Telegram Bot linked to FastAPI.

Supports all 8 roadmap commands:
- ``/start``                          Initialize session & verify server-side identity
- ``/ask <question>``                 Documentary RAG question
- ``/analyze [question]`` + photo     VLM + multimodal RAG analysis of equipment photo
- ``/history <equipment_id>``         Equipment maintenance history (MCP)
- ``/tickets <equipment_id>``         Open maintenance tickets (MCP)
- ``/create_ticket <id> | <issue>``   Draft ticket (pauses at LangGraph approval interrupt)
- ``/approve [draft_id]``             Approve exact frozen draft content
- ``/cancel [draft_id]``              Cancel pending draft

Security:
- Never hardcodes secrets; reads ``TELEGRAM_BOT_TOKEN`` and ``MAINTIDOC_API_URL`` from env.
- Passes ``X-Telegram-User-Id`` to FastAPI so identity mapping and RBAC are enforced
  strictly server-side.
- Binds ``/approve`` to the exact ``content_hash`` returned when the draft was proposed.

Run:
    $env:TELEGRAM_BOT_TOKEN = "<your-bot-token>"
    $env:MAINTIDOC_API_URL = "http://127.0.0.1:8000"
    poetry run python -m bot.telegram_bot
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable

import requests

logger = logging.getLogger("maintidoc.telegram_bot")

DEFAULT_API_URL = os.getenv("MAINTIDOC_API_URL", "http://127.0.0.1:8000").rstrip("/")
TELEGRAM_API_BASE = "https://api.telegram.org"


class FastAPIBackendClient:
    """Thin HTTP client from the Telegram bot to the MAINTiDOC FastAPI server."""

    def __init__(self, api_url: str = DEFAULT_API_URL, timeout: int = 300) -> None:
        self.api_url = api_url.rstrip("/")
        self.timeout = timeout

    def _headers(self, telegram_user_id: str) -> dict[str, str]:
        return {"X-Telegram-User-Id": str(telegram_user_id)}

    def _handle(self, resp: requests.Response) -> dict[str, Any]:
        if not resp.ok:
            try:
                detail = resp.json().get("detail")
            except ValueError:
                detail = resp.text[:250]
            raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
        return resp.json()

    def whoami(self, telegram_user_id: str) -> dict[str, Any]:
        r = requests.get(
            f"{self.api_url}/mcp/whoami",
            headers=self._headers(telegram_user_id),
            timeout=15,
        )
        return self._handle(r)

    def ask(self, telegram_user_id: str, question: str) -> dict[str, Any]:
        # Verify identity server-side before querying RAG
        self.whoami(telegram_user_id)
        r = requests.post(
            f"{self.api_url}/agent/ask",
            headers=self._headers(telegram_user_id),
            json={"question": question},
            timeout=self.timeout,
        )
        return self._handle(r)

    def analyze_image(
        self,
        telegram_user_id: str,
        image_bytes: bytes,
        filename: str = "photo.jpg",
        question: str = "",
    ) -> dict[str, Any]:
        self.whoami(telegram_user_id)
        r = requests.post(
            f"{self.api_url}/agent/analyze-image",
            headers=self._headers(telegram_user_id),
            files={"file": (filename, image_bytes, "image/jpeg")},
            data={"question": question},
            timeout=self.timeout,
        )
        return self._handle(r)

    def get_history(self, telegram_user_id: str, equipment_id: str) -> dict[str, Any]:
        r = requests.get(
            f"{self.api_url}/mcp/equipment/{equipment_id}/history",
            headers=self._headers(telegram_user_id),
            timeout=30,
        )
        return self._handle(r)

    def get_open_tickets(self, telegram_user_id: str, equipment_id: str) -> dict[str, Any]:
        r = requests.get(
            f"{self.api_url}/mcp/equipment/{equipment_id}/tickets",
            headers=self._headers(telegram_user_id),
            timeout=30,
        )
        return self._handle(r)

    def create_ticket_draft(
        self,
        telegram_user_id: str,
        equipment_id: str,
        issue_summary: str,
    ) -> dict[str, Any]:
        r = requests.post(
            f"{self.api_url}/mcp/tickets/draft",
            headers=self._headers(telegram_user_id),
            json={"equipment_id": equipment_id, "issue_summary": issue_summary},
            timeout=30,
        )
        return self._handle(r)

    def approve_ticket(
        self,
        telegram_user_id: str,
        draft_id: str,
        content_hash: str,
    ) -> dict[str, Any]:
        r = requests.post(
            f"{self.api_url}/mcp/tickets/{draft_id}/approve",
            headers=self._headers(telegram_user_id),
            json={"content_hash": content_hash},
            timeout=30,
        )
        return self._handle(r)

    def cancel_ticket(self, telegram_user_id: str, draft_id: str) -> dict[str, Any]:
        r = requests.post(
            f"{self.api_url}/mcp/tickets/{draft_id}/cancel",
            headers=self._headers(telegram_user_id),
            json={},
            timeout=30,
        )
        return self._handle(r)


class TelegramBotHandler:
    """Stateless-friendly command router for all 8 MAINTiDOC Telegram commands."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        # Per-user pending drafts: user_id -> {draft_id: {"content_hash": ..., "title": ...}}
        self.pending_drafts: dict[str, dict[str, dict[str, str]]] = {}

    def handle_text_command(
        self,
        *,
        telegram_user_id: str,
        text: str,
        photo_bytes: bytes | None = None,
        photo_filename: str = "photo.jpg",
    ) -> str:
        raw = (text or "").strip()
        if photo_bytes is not None and (not raw or raw.startswith("/analyze")):
            question = raw[len("/analyze"):].strip() if raw.startswith("/analyze") else raw
            return self._cmd_analyze(telegram_user_id, photo_bytes, photo_filename, question)

        if not raw.startswith("/"):
            return (
                "Use a command to interact with MAINTiDOC:\n"
                "/start, /ask, /analyze (with photo), /history, /tickets, "
                "/create_ticket, /approve, /cancel"
            )

        parts = raw.split(maxsplit=1)
        cmd = parts[0].split("@")[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        try:
            if cmd == "/start":
                return self._cmd_start(telegram_user_id)
            if cmd == "/ask":
                return self._cmd_ask(telegram_user_id, arg)
            if cmd == "/analyze":
                if photo_bytes is None:
                    return "Please attach a photograph of the equipment with `/analyze <optional question>`."
                return self._cmd_analyze(telegram_user_id, photo_bytes, photo_filename, arg)
            if cmd == "/history":
                return self._cmd_history(telegram_user_id, arg)
            if cmd == "/tickets":
                return self._cmd_tickets(telegram_user_id, arg)
            if cmd == "/create_ticket":
                return self._cmd_create_ticket(telegram_user_id, arg)
            if cmd == "/approve":
                return self._cmd_approve(telegram_user_id, arg)
            if cmd == "/cancel":
                return self._cmd_cancel(telegram_user_id, arg)
            return f"Unknown command `{cmd}`. Send /start to see available commands."
        except RuntimeError as exc:
            return f"Action blocked or failed: {exc}"

    def _cmd_start(self, tg_id: str) -> str:
        me = self.backend.whoami(tg_id)
        return (
            f"MAINTiDOC session initialized.\n"
            f"Identity: {me['display_name']} (`{me['user_id']}`, role: `{me['role']}`)\n\n"
            "Commands:\n"
            "• /ask <question> — Documentary RAG question\n"
            "• /analyze [question] + photo — Equipment photo VLM + RAG\n"
            "• /history <equipment_id> — Maintenance history\n"
            "• /tickets <equipment_id> — Open tickets\n"
            "• /create_ticket <equipment_id> | <issue> — Draft ticket (requires approval)\n"
            "• /approve [draft_id] — Approve exact draft\n"
            "• /cancel [draft_id] — Cancel pending draft"
        )

    def _cmd_ask(self, tg_id: str, question: str) -> str:
        if len(question) < 3:
            return "Usage: `/ask <your technical question>`"
        res = self.backend.ask(tg_id, question)
        sources = res.get("sources") or []
        refs = "\n".join(
            f"- [{s['id']}] {s['file_name']} (p.{s['page']})"
            for s in sources[:5]
        )
        reply = res.get("answer", "No answer returned.")
        if refs:
            reply += f"\n\nSources:\n{refs}"
        return reply

    def _cmd_analyze(
        self,
        tg_id: str,
        photo_bytes: bytes,
        filename: str,
        question: str,
    ) -> str:
        res = self.backend.analyze_image(tg_id, photo_bytes, filename=filename, question=question)
        status = res.get("status", "unknown")
        lines = [res.get("answer", "No answer returned.")]
        if status == "needs_clarification":
            qs = res.get("clarification_questions") or []
            if qs:
                lines.append("\nClarification needed:")
                lines.extend(f"- {q}" for q in qs)
        else:
            citations = res.get("citations") or []
            if citations:
                lines.append("\nSources:")
                lines.extend(
                    f"- [{c['id']}] {c['file_name']} (p.{c['page']})"
                    for c in citations[:5]
                )
        uncertainties = res.get("uncertainties") or []
        if uncertainties:
            lines.append("\nUncertainties:")
            lines.extend(f"- {u}" for u in uncertainties[:3])
        return "\n".join(lines)

    def _cmd_history(self, tg_id: str, equipment_id: str) -> str:
        eq = equipment_id.strip().upper()
        if not eq:
            return "Usage: `/history <equipment_id>` (e.g., `/history PUMP-CR15-01`)"
        res = self.backend.get_history(tg_id, eq)
        equip = res["equipment"]
        lines = [
            f"History for {equip['equipment_id']} ({equip['manufacturer']} {equip['model']} — {equip['location']}):"
        ]
        for ev in res.get("history", []):
            lines.append(f"- {ev['event_date']} [{ev['event_type']}]: {ev['summary']}")
        return "\n".join(lines)

    def _cmd_tickets(self, tg_id: str, equipment_id: str) -> str:
        eq = equipment_id.strip().upper()
        if not eq:
            return "Usage: `/tickets <equipment_id>` (e.g., `/tickets PUMP-CR15-01`)"
        res = self.backend.get_open_tickets(tg_id, eq)
        tickets = res.get("open_tickets", [])
        if not tickets:
            return f"No open tickets for {eq}."
        lines = [f"Open tickets for {eq} ({len(tickets)}):"]
        for tk in tickets:
            lines.append(f"- {tk['ticket_id']}: {tk['title']} (by {tk['created_by']})")
        return "\n".join(lines)

    def _cmd_create_ticket(self, tg_id: str, arg: str) -> str:
        if "|" not in arg:
            return "Usage: `/create_ticket <equipment_id> | <issue description>`"
        eq, issue = [part.strip() for part in arg.split("|", 1)]
        if not eq or len(issue) < 5:
            return "Provide both equipment ID and an issue summary (min 5 chars)."
        draft = self.backend.create_ticket_draft(tg_id, eq.upper(), issue)
        draft_id = draft["draft_id"]
        self.pending_drafts.setdefault(str(tg_id), {})[draft_id] = {
            "content_hash": draft["content_hash"],
            "title": draft["draft_title"],
        }
        return (
            f"Ticket draft `{draft_id}` prepared (NOT created yet — awaiting approval):\n"
            f"Equipment: {draft['equipment_id']}\n"
            f"Title: {draft['draft_title']}\n"
            f"Description: {draft['draft_description']}\n"
            f"Hash: `{draft['content_hash'][:16]}...`\n\n"
            f"Reply `/approve {draft_id}` to create, or `/cancel {draft_id}` to abort."
        )

    def _resolve_draft_id(self, tg_id: str, draft_id: str) -> tuple[str, str]:
        user_drafts = self.pending_drafts.get(str(tg_id), {})
        target = draft_id.strip() or (list(user_drafts.keys())[-1] if user_drafts else "")
        if not target or target not in user_drafts:
            raise RuntimeError("No matching pending draft found. Run `/create_ticket` first.")
        return target, user_drafts[target]["content_hash"]

    def _cmd_approve(self, tg_id: str, draft_id: str) -> str:
        target, content_hash = self._resolve_draft_id(tg_id, draft_id)
        res = self.backend.approve_ticket(tg_id, target, content_hash)
        ticket = res["ticket_result"]["ticket"]
        self.pending_drafts.get(str(tg_id), {}).pop(target, None)
        replay = " (idempotent replay)" if res["ticket_result"].get("idempotent_replay") else ""
        return (
            f"Ticket `{ticket['ticket_id']}` created{replay}.\n"
            f"Equipment: {ticket['equipment_id']}\n"
            f"Title: {ticket['title']}\n"
            f"Approved by: {ticket['approved_by']}"
        )

    def _cmd_cancel(self, tg_id: str, draft_id: str) -> str:
        target, _ = self._resolve_draft_id(tg_id, draft_id)
        self.backend.cancel_ticket(tg_id, target)
        self.pending_drafts.get(str(tg_id), {}).pop(target, None)
        return f"Draft `{target}` cancelled. No ticket was created."


class TelegramPollingRunner:
    """Long-polling runner using the official Telegram Bot HTTP API."""

    def __init__(self, token: str, api_url: str = DEFAULT_API_URL) -> None:
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN is required.")
        self.token = token
        self.base_url = f"{TELEGRAM_API_BASE}/bot{token}"
        self.handler = TelegramBotHandler(FastAPIBackendClient(api_url=api_url))
        self.offset = 0

    def _download_photo(self, file_id: str) -> bytes:
        meta = requests.get(f"{self.base_url}/getFile", params={"file_id": file_id}, timeout=20).json()
        file_path = meta["result"]["file_path"]
        resp = requests.get(f"{TELEGRAM_API_BASE}/file/bot{self.token}/{file_path}", timeout=30)
        resp.raise_for_status()
        return resp.content

    def _send_message(self, chat_id: int, text: str) -> None:
        # Telegram messages have a 4096-character limit
        for i in range(0, len(text), 3900):
            requests.post(
                f"{self.base_url}/sendMessage",
                json={"chat_id": chat_id, "text": text[i : i + 3900]},
                timeout=20,
            )

    def run_forever(self) -> None:
        logger.info("MAINTiDOC Telegram bot polling started...")
        while True:
            try:
                resp = requests.get(
                    f"{self.base_url}/getUpdates",
                    params={"timeout": 30, "offset": self.offset},
                    timeout=40,
                ).json()
                for update in resp.get("result", []):
                    self.offset = update["update_id"] + 1
                    msg = update.get("message") or {}
                    chat_id = (msg.get("chat") or {}).get("id")
                    user_id = str((msg.get("from") or {}).get("id", ""))
                    if not chat_id or not user_id:
                        continue
                    text = msg.get("text") or msg.get("caption") or ""
                    photo_bytes = None
                    if msg.get("photo"):
                        largest = msg["photo"][-1]
                        photo_bytes = self._download_photo(largest["file_id"])
                    reply = self.handler.handle_text_command(
                        telegram_user_id=user_id,
                        text=text,
                        photo_bytes=photo_bytes,
                    )
                    self._send_message(chat_id, reply)
            except KeyboardInterrupt:
                break
            except Exception as exc:
                logger.warning("Polling error: %s", exc)
                time.sleep(3)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    api_url = os.getenv("MAINTIDOC_API_URL", DEFAULT_API_URL)
    TelegramPollingRunner(token=token, api_url=api_url).run_forever()


if __name__ == "__main__":
    main()
