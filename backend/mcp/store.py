"""SQLite-backed maintenance history and ticket store for the MCP demo server."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.mcp.security import normalize_ticket_fields

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "mcp_maintenance.db"

SEED_EQUIPMENT = [
    ("PUMP-CR15-01", "Grundfos", "CR 15-4", "pumps", "Plant A — Cooling Loop 1", "operational"),
    ("PUMP-CRE10-02", "Grundfos", "CRE 10-6", "pumps", "Plant A — Booster Station", "operational"),
    ("MOTOR-ABB-M3BP-01", "ABB", "M3BP 160MLB 4", "motors", "Plant B — Line 2 Drive", "operational"),
    ("MOTOR-WEG-W22-03", "WEG", "W22 IE3 22kW", "motors", "Plant B — Compressor Bay", "operational"),
]

SEED_HISTORY = [
    (
        "HIST-001",
        "PUMP-CR15-01",
        "2026-08-14",
        "preventive",
        "Replaced mechanical shaft seal cartridge and verified coupling alignment.",
        "tech_alice",
        "grundfos_cr_manual.pdf p.30",
    ),
    (
        "HIST-002",
        "PUMP-CR15-01",
        "2026-10-02",
        "inspection",
        "Measured discharge pressure (6.2 bar) and checked starter holding coil voltage.",
        "sup_bob",
        "grundfos_cr_manual.pdf p.30",
    ),
    (
        "HIST-003",
        "PUMP-CRE10-02",
        "2026-09-19",
        "preventive",
        "Cleaned motor cooling fins and verified 50 mm ventilation clearance.",
        "tech_alice",
        "grundfos_cre_manual.pdf p.18",
    ),
    (
        "HIST-004",
        "MOTOR-ABB-M3BP-01",
        "2026-07-22",
        "corrective",
        "Re-aligned motor shaft with laser alignment tool after elevated vibration alarm (4.8 mm/s).",
        "tech_alice",
        "abb_low_voltage_motors.pdf p.26",
    ),
    (
        "HIST-005",
        "MOTOR-ABB-M3BP-01",
        "2026-11-05",
        "preventive",
        "Measured winding insulation resistance (250 MOhm at 500V DC); regreased DE/NDE bearings.",
        "sup_bob",
        "abb_low_voltage_motors.pdf p.10",
    ),
    (
        "HIST-006",
        "MOTOR-WEG-W22-03",
        "2026-09-03",
        "inspection",
        "Verified foundation bolt torque and terminal box grounding continuity.",
        "tech_alice",
        "weg_electric_motors.pdf p.32",
    ),
]

SEED_TICKETS = [
    (
        "TKT-2026-0001",
        "PUMP-CR15-01",
        "Intermittent weeping near mechanical seal",
        "Minor moisture observed around shaft seal housing during morning shift; monitor and schedule seal kit inspection.",
        "open",
        "tech_alice",
        "tech_alice",
        "seed-tkt-0001",
        "2026-11-18T08:30:00+00:00",
    ),
    (
        "TKT-2026-0002",
        "MOTOR-ABB-M3BP-01",
        "Elevated NDE bearing vibration during full load",
        "Technician reported intermittent vibration increase at 100% load; check bearing condition and coupling balance.",
        "open",
        "sup_bob",
        "sup_bob",
        "seed-tkt-0002",
        "2026-11-24T14:15:00+00:00",
    ),
]


class MaintenanceStore:
    """SQLite persistence layer for equipment history and idempotent maintenance tickets."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        # Keep a persistent connection for :memory: databases
        self._memory_conn: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    def _connect(self) -> sqlite3.Connection:
        if self._memory_conn is not None:
            return self._memory_conn
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS equipment (
                    equipment_id TEXT PRIMARY KEY,
                    manufacturer TEXT NOT NULL,
                    model TEXT NOT NULL,
                    equipment_family TEXT NOT NULL,
                    location TEXT NOT NULL,
                    status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS maintenance_history (
                    event_id TEXT PRIMARY KEY,
                    equipment_id TEXT NOT NULL,
                    event_date TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    performed_by TEXT NOT NULL,
                    manual_reference TEXT
                );
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    equipment_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    approved_by TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    created_at_utc TEXT NOT NULL
                );
                """
            )
            count = conn.execute("SELECT COUNT(*) FROM equipment").fetchone()[0]
            if count == 0:
                conn.executemany(
                    "INSERT INTO equipment VALUES (?, ?, ?, ?, ?, ?)",
                    SEED_EQUIPMENT,
                )
                conn.executemany(
                    "INSERT INTO maintenance_history VALUES (?, ?, ?, ?, ?, ?, ?)",
                    SEED_HISTORY,
                )
                conn.executemany(
                    "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    SEED_TICKETS,
                )
            conn.commit()
        finally:
            if self._memory_conn is None:
                conn.close()

    def list_equipment(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM equipment ORDER BY equipment_id").fetchall()
            return [dict(r) for r in rows]
        finally:
            if self._memory_conn is None:
                conn.close()

    def get_equipment(self, equipment_id: str) -> dict[str, Any] | None:
        eq = equipment_id.strip().upper()
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM equipment WHERE equipment_id = ?", (eq,)).fetchone()
            return dict(row) if row else None
        finally:
            if self._memory_conn is None:
                conn.close()

    def get_equipment_history(self, equipment_id: str) -> dict[str, Any]:
        eq = equipment_id.strip().upper()
        equipment = self.get_equipment(eq)
        if equipment is None:
            raise KeyError(f"Equipment '{eq}' not found in maintenance registry.")
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM maintenance_history WHERE equipment_id = ? ORDER BY event_date DESC",
                (eq,),
            ).fetchall()
            return {
                "equipment": equipment,
                "history_count": len(rows),
                "history": [dict(r) for r in rows],
            }
        finally:
            if self._memory_conn is None:
                conn.close()

    def get_open_tickets(self, equipment_id: str) -> dict[str, Any]:
        eq = equipment_id.strip().upper()
        equipment = self.get_equipment(eq)
        if equipment is None:
            raise KeyError(f"Equipment '{eq}' not found in maintenance registry.")
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT ticket_id, equipment_id, title, description, status, created_by, approved_by, created_at_utc "
                "FROM tickets WHERE equipment_id = ? AND status = 'open' ORDER BY created_at_utc DESC",
                (eq,),
            ).fetchall()
            return {
                "equipment": equipment,
                "open_ticket_count": len(rows),
                "open_tickets": [dict(r) for r in rows],
            }
        finally:
            if self._memory_conn is None:
                conn.close()

    def create_ticket_idempotent(
        self,
        *,
        equipment_id: str,
        title: str,
        description: str,
        created_by: str,
        approved_by: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        eq, clean_title, clean_desc = normalize_ticket_fields(equipment_id, title, description)
        if self.get_equipment(eq) is None:
            raise KeyError(f"Equipment '{eq}' not found in maintenance registry.")
        if len(clean_title) < 3:
            raise ValueError("Ticket title must contain at least 3 characters.")
        if len(clean_desc) < 10:
            raise ValueError("Ticket description must contain at least 10 characters.")

        conn = self._connect()
        try:
            existing = conn.execute(
                "SELECT ticket_id, equipment_id, title, description, status, created_by, approved_by, created_at_utc "
                "FROM tickets WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                return {
                    "created": False,
                    "idempotent_replay": True,
                    "ticket": dict(existing),
                }

            next_num = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] + 1
            ticket_id = f"TKT-2026-{next_num:04d}"
            created_at = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ticket_id,
                    eq,
                    clean_title,
                    clean_desc,
                    "open",
                    created_by,
                    approved_by,
                    idempotency_key,
                    created_at,
                ),
            )
            conn.commit()
            row = conn.execute(
                "SELECT ticket_id, equipment_id, title, description, status, created_by, approved_by, created_at_utc "
                "FROM tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
            return {
                "created": True,
                "idempotent_replay": False,
                "ticket": dict(row),
            }
        finally:
            if self._memory_conn is None:
                conn.close()
