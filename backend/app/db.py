"""SQLite WAL persistence layer, schema initialization, and deterministic seed data."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


def utc_now_iso() -> str:
    """Return RFC 3339 UTC timestamp with millisecond precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def open_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection configured with WAL, foreign keys, and busy timeout."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


@contextmanager
def begin_immediate(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Serialize concurrent writers via SQLite BEGIN IMMEDIATE."""
    conn.execute("BEGIN IMMEDIATE;")
    try:
        yield conn
    except Exception:
        conn.execute("ROLLBACK;")
        raise
    else:
        conn.execute("COMMIT;")


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS loto_sessions (
    session_id TEXT PRIMARY KEY,
    panel_id TEXT NOT NULL REFERENCES assets(panel_id),
    operator_id TEXT NOT NULL,
    source_mode TEXT NOT NULL CHECK(source_mode IN ('LIVE_WEBCAM', 'SIMULATED_HELMET')),
    ble_profile TEXT NOT NULL CHECK(ble_profile IN ('VALID_3PHASE_LDL', 'LIVE_240V_HAZARD', 'OPEN_LEAD_FAULT', 'LOW_BATTERY_DC')),
    worker_language TEXT NOT NULL DEFAULT 'auto',
    current_state TEXT NOT NULL,
    live_status TEXT NOT NULL DEFAULT 'DISCONNECTED',
    resumption_handle TEXT,
    retry_count INTEGER NOT NULL DEFAULT 0,
    gate_locked INTEGER NOT NULL DEFAULT 0,
    last_visual_verdict TEXT,
    abort_reason TEXT,
    version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_active_panel
    ON loto_sessions(panel_id)
    WHERE current_state NOT IN ('CLOSED', 'ABORTED_PRE_LOCK');

CREATE TABLE IF NOT EXISTS assets (
    panel_id TEXT PRIMARY KEY,
    bay_name TEXT NOT NULL,
    voltage_rating TEXT NOT NULL,
    breaker_id TEXT NOT NULL,
    isolation_point TEXT NOT NULL,
    schematic_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS schematics_and_spares (
    part_id TEXT PRIMARY KEY,
    panel_id TEXT NOT NULL REFERENCES assets(panel_id),
    component_ref TEXT NOT NULL,
    part_name TEXT NOT NULL,
    spec_rating TEXT NOT NULL,
    stock_qty INTEGER NOT NULL,
    unit_cost_inr INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS fault_history (
    fault_id TEXT PRIMARY KEY,
    panel_id TEXT NOT NULL REFERENCES assets(panel_id),
    occurred_at TEXT NOT NULL,
    fault_code TEXT NOT NULL,
    component_ref TEXT NOT NULL,
    structured_summary TEXT NOT NULL,
    raw_notes TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ble_readings (
    reading_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES loto_sessions(session_id),
    panel_id TEXT NOT NULL REFERENCES assets(panel_id),
    utc_ts TEXT NOT NULL,
    nonce TEXT NOT NULL UNIQUE,
    mode TEXT NOT NULL,
    battery_ok INTEGER NOT NULL,
    live_before_v REAL NOT NULL,
    dead_6pt_json TEXT NOT NULL,
    live_after_v REAL NOT NULL,
    hmac_sig TEXT NOT NULL,
    consumed_at TEXT
);

CREATE TABLE IF NOT EXISTS work_orders (
    wo_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES loto_sessions(session_id),
    panel_id TEXT NOT NULL REFERENCES assets(panel_id),
    status TEXT NOT NULL CHECK(status IN ('OPEN', 'WORK_AUTHORIZED', 'CLOSED', 'ABORTED')),
    fault_summary TEXT NOT NULL,
    created_at TEXT NOT NULL,
    closed_at TEXT
);

CREATE TABLE IF NOT EXISTS repair_plans (
    plan_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES loto_sessions(session_id),
    wo_id TEXT NOT NULL REFERENCES work_orders(wo_id),
    diagnosis_text TEXT NOT NULL,
    parts_json TEXT NOT NULL,
    estimated_cost_inr INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('STAGED', 'COMMITTED', 'CANCELLED')),
    decided_by TEXT,
    created_turn_epoch INTEGER NOT NULL DEFAULT 0,
    version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_events (
    session_id TEXT NOT NULL REFERENCES loto_sessions(session_id),
    seq_id INTEGER NOT NULL,
    utc_ts TEXT NOT NULL,
    event_type TEXT NOT NULL,
    source_mode TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    dfa_from TEXT NOT NULL,
    dfa_to TEXT NOT NULL,
    verdict TEXT NOT NULL,
    canonical_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    event_sig TEXT NOT NULL,
    entry_hash TEXT NOT NULL,
    blob_paths_json TEXT NOT NULL,
    PRIMARY KEY (session_id, seq_id)
);
"""


def init_db(conn: sqlite3.Connection) -> None:
    """Create schema tables and idempotently seed MCC-04 demo asset data."""
    conn.executescript(_SCHEMA_SQL)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(loto_sessions)").fetchall()}
    if "worker_language" not in cols:
        with begin_immediate(conn):
            conn.execute(
                "ALTER TABLE loto_sessions ADD COLUMN worker_language TEXT NOT NULL DEFAULT 'auto'"
            )
    with begin_immediate(conn):
        existing = conn.execute("SELECT 1 FROM assets WHERE panel_id = 'MCC-04'").fetchone()
        if existing:
            return
        schematic = {
            "panel_id": "MCC-04",
            "supply": "415V 3-Phase 50Hz AC + 240V Control Transformer",
            "main_breaker": "BK-404 (100A MCCB)",
            "disconnect_switch": "DS-404 (Lockable Rotary Isolator)",
            "components": [
                {"ref": "K2", "type": "3-Pole Power Contactor", "coil": "240V AC", "rating": "415V 32A"},
                {"ref": "OL2", "type": "Bimetallic Thermal Overload Relay", "range": "24-32A"},
                {"ref": "F1", "type": "HRC Control Fuse", "rating": "40A gG"},
                {"ref": "AUX1", "type": "Auxiliary Contact Block", "contacts": "1NO+1NC"},
            ],
        }
        conn.execute(
            """
            INSERT INTO assets (panel_id, bay_name, voltage_rating, breaker_id, isolation_point, schematic_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "MCC-04",
                "Line-2 Conveyor Drive Bay",
                "415V 3-Phase / 240V Control",
                "BK-404",
                "DS-404 Rotary Isolator",
                json.dumps(schematic, sort_keys=True),
            ),
        )
        spares = [
            ("SP-K2-240", "MCC-04", "K2", "Schneider LC1D32 3-Pole Contactor (240V AC Coil)", "415V / 32A", 4, 4850),
            ("SP-OL2-32", "MCC-04", "OL2", "LRD32 Thermal Overload Relay (23-32A)", "Class 10A", 6, 2650),
            ("SP-F1-40A", "MCC-04", "F1", "40A gG HRC Fuse Cartridge Set (3-Pack)", "500V AC", 12, 950),
            ("SP-AUX-11", "MCC-04", "AUX1", "LADN11 Front Auxiliary Contact Block (1NO+1NC)", "240V AC", 9, 780),
        ]
        conn.executemany(
            """
            INSERT INTO schematics_and_spares (part_id, panel_id, component_ref, part_name, spec_rating, stock_qty, unit_cost_inr)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            spares,
        )
        faults = [
            (
                "FLT-2026-081",
                "MCC-04",
                "2026-10-14T08:22:00Z",
                "OVL-TRIP",
                "OL2",
                "Thermal overload relay OL2 tripped on high belt start current; reset after cooling.",
                "Checked conveyor jam, reset OL2 thermal overload relay. Phase currents balanced.",
            ),
            (
                "FLT-2026-109",
                "MCC-04",
                "2026-11-28T16:40:00Z",
                "COIL-CHATTER",
                "K2",
                "Contactor K2 coil chatter observed during low control voltage dip.",
                "Cleaned K2 auxiliary terminals and tightened control fuse F1 holder.",
            ),
        ]
        conn.executemany(
            """
            INSERT INTO fault_history (fault_id, panel_id, occurred_at, fault_code, component_ref, structured_summary, raw_notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            faults,
        )
