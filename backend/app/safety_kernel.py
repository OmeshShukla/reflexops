"""Deterministic 12-state LOTO safety kernel enforcing OSHA/NFPA invariants & audit trail."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from app.audit import append_audit_event
from app.ble import generate_ble_reading, validate_ble_reading
from app.db import begin_immediate, utc_now_iso
from app.decision_client import (
    DecisionAPIError,
    DecisionClient,
    DecisionTimeoutError,
    VisualDecisionResult,
)
from app.policy import LotoPolicy
from app.repair_planner import RepairPlanner, scan_fault_notes, validate_and_price_parts


class ConflictError(RuntimeError):
    """HTTP 409 conflict (panel lock, version mismatch, or terminal state)."""


class ForbiddenError(RuntimeError):
    """HTTP 403 forbidden (hazard override prohibited, invalid source_mode)."""


class NotFoundError(RuntimeError):
    """HTTP 404 resource not found."""


class ValidationBadRequestError(ValueError):
    """HTTP 400 invalid request payload."""


@dataclass
class FrameLookup:
    """Result of querying the server-side timestamped JPEG ring buffer."""

    jpeg_bytes: bytes | None
    age_s: float | None = None


class SafetyKernel:
    """Single deterministic authority over all DFA transitions, DB writes, and audit logs."""

    def __init__(
        self,
        *,
        conn: sqlite3.Connection,
        policy: LotoPolicy,
        decision_client: DecisionClient,
        repair_planner: RepairPlanner,
        priv_key: Ed25519PrivateKey,
        evidence_dir: Path,
        ble_hmac_secret: str,
    ):
        self.conn = conn
        self.policy = policy
        self.decision_client = decision_client
        self.repair_planner = repair_planner
        self.priv_key = priv_key
        self.evidence_dir = evidence_dir
        self.ble_hmac_secret = ble_hmac_secret

    def _get_session_or_raise(self, session_id: str) -> dict[str, Any]:
        row = self.conn.execute(
            "SELECT * FROM loto_sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if not row:
            raise NotFoundError(f"Session '{session_id}' not found")
        return dict(row)

    def create_session(
        self,
        *,
        panel_id: str,
        operator_id: str,
        source_mode: str,
        ble_profile: str = "VALID_3PHASE_LDL",
        worker_language: str = "auto",
    ) -> dict[str, Any]:
        """Create a new LOTO session locking source_mode, ble_profile, and panel lock."""
        if source_mode not in ("LIVE_WEBCAM", "SIMULATED_HELMET"):
            raise ValidationBadRequestError(f"Invalid source_mode: {source_mode}")
        if ble_profile not in ("VALID_3PHASE_LDL", "LIVE_240V_HAZARD", "OPEN_LEAD_FAULT", "LOW_BATTERY_DC"):
            raise ValidationBadRequestError(f"Invalid ble_profile: {ble_profile}")
        if worker_language not in ("auto", "hi-en", "hi", "en", "es", "ta"):
            raise ValidationBadRequestError(f"Invalid worker_language: {worker_language}")

        asset = self.conn.execute("SELECT 1 FROM assets WHERE panel_id = ?", (panel_id,)).fetchone()
        if not asset:
            raise NotFoundError(f"Asset '{panel_id}' not found")

        session_id = f"S-{uuid.uuid4().hex[:8].upper()}"
        now = utc_now_iso()
        try:
            with begin_immediate(self.conn):
                self.conn.execute(
                    """
                    INSERT INTO loto_sessions (
                        session_id, panel_id, operator_id, source_mode, ble_profile, worker_language,
                        current_state, live_status, retry_count, gate_locked, version, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'IDLE', 'DISCONNECTED', 0, 0, 1, ?, ?)
                    """,
                    (session_id, panel_id, operator_id, source_mode, ble_profile, worker_language, now, now),
                )
                append_audit_event(
                    self.conn,
                    self.priv_key,
                    self.evidence_dir,
                    session_id=session_id,
                    utc_ts=now,
                    event_type="SESSION_CREATED",
                    source_mode=source_mode,
                    ble_profile=ble_profile,
                    actor_id=operator_id,
                    model_version="deterministic-kernel",
                    dfa_from="NONE",
                    dfa_to="IDLE",
                    verdict="ALLOWED",
                    extra={"panel_id": panel_id},
                )
        except sqlite3.IntegrityError as exc:
            raise ConflictError(f"Panel '{panel_id}' already has an active LOTO session") from exc

        return self.get_session_snapshot(session_id)

    def get_session_snapshot(self, session_id: str) -> dict[str, Any]:
        """Return full persisted session state, work orders, BLE readings, plans, and audit chain."""
        sess = self._get_session_or_raise(session_id)
        asset = dict(
            self.conn.execute("SELECT * FROM assets WHERE panel_id = ?", (sess["panel_id"],)).fetchone()
        )
        spares = [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM schematics_and_spares WHERE panel_id = ? ORDER BY part_id",
                (sess["panel_id"],),
            ).fetchall()
        ]
        work_orders = [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM work_orders WHERE session_id = ? ORDER BY created_at DESC", (session_id,)
            ).fetchall()
        ]
        ble_readings = [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM ble_readings WHERE session_id = ? ORDER BY utc_ts DESC", (session_id,)
            ).fetchall()
        ]
        repair_plans = [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM repair_plans WHERE session_id = ? ORDER BY created_at DESC", (session_id,)
            ).fetchall()
        ]
        audit_events = [
            dict(r)
            for r in self.conn.execute(
                "SELECT session_id, seq_id, utc_ts, event_type, source_mode, actor_id, dfa_from, dfa_to, verdict, prev_hash, event_sig, entry_hash, blob_paths_json FROM audit_events WHERE session_id = ? ORDER BY seq_id ASC",
                (session_id,),
            ).fetchall()
        ]
        return {
            "session": sess,
            "compiled_tools": self.policy.compiled_tool_names(sess["current_state"]),
            "asset": asset,
            "spares": spares,
            "work_orders": work_orders,
            "ble_readings": ble_readings,
            "repair_plans": repair_plans,
            "audit_events": audit_events,
        }

    def record_ble_reading(self, session_id: str, actor_id: str = "ble_hardware_sim") -> dict[str, Any]:
        """Trigger startup-locked simulated BLE reading (REST only, unreachable by LLM tools)."""
        sess = self._get_session_or_raise(session_id)
        if self.policy.states[sess["current_state"]].terminal:
            raise ConflictError("Cannot record BLE reading on terminal session")

        payload = generate_ble_reading(
            session_id=session_id,
            panel_id=sess["panel_id"],
            ble_profile=sess["ble_profile"],
            hmac_secret=self.ble_hmac_secret,
        )
        raw_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
        with begin_immediate(self.conn):
            self.conn.execute(
                """
                INSERT INTO ble_readings (
                    reading_id, session_id, panel_id, utc_ts, nonce, mode,
                    battery_ok, live_before_v, dead_6pt_json, live_after_v, hmac_sig, consumed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    payload["reading_id"],
                    session_id,
                    sess["panel_id"],
                    payload["utc_ts"],
                    payload["nonce"],
                    payload["mode"],
                    1 if payload["battery_ok"] else 0,
                    payload["live_before_v"],
                    json.dumps(payload["dead_6pt_v"], sort_keys=True),
                    payload["live_after_v"],
                    payload["hmac_sig"],
                ),
            )
            append_audit_event(
                self.conn,
                self.priv_key,
                self.evidence_dir,
                session_id=session_id,
                utc_ts=payload["utc_ts"],
                event_type="BLE_READING_RECORDED",
                source_mode=sess["source_mode"],
                ble_profile=sess["ble_profile"],
                actor_id=actor_id,
                model_version="ble-sim-v1",
                dfa_from=sess["current_state"],
                dfa_to=sess["current_state"],
                verdict="RECORDED",
                ble_payload_bytes=raw_bytes,
                extra={"reading_id": payload["reading_id"]},
            )
        return payload

    def record_watchdog_stop(
        self,
        *,
        session_id: str,
        operator_utterance: str,
        skip_prob: float,
        frame_jpeg: bytes | None,
        model_version: str,
    ) -> dict[str, Any]:
        """Log a deterministic SAFETY_WATCHDOG_STOP audit event."""
        sess = self._get_session_or_raise(session_id)
        now = utc_now_iso()
        with begin_immediate(self.conn):
            ev = append_audit_event(
                self.conn,
                self.priv_key,
                self.evidence_dir,
                session_id=session_id,
                utc_ts=now,
                event_type="SAFETY_WATCHDOG_STOP",
                source_mode=sess["source_mode"],
                ble_profile=sess["ble_profile"],
                actor_id=sess["operator_id"],
                model_version=model_version,
                dfa_from=sess["current_state"],
                dfa_to=sess["current_state"],
                verdict="BLOCKED",
                decision_probs={"skipping_safety": skip_prob},
                transcript_text=operator_utterance,
                frame_jpeg_bytes=frame_jpeg,
            )
        return ev

    def record_out_of_order_block(
        self,
        *,
        session_id: str,
        operator_utterance: str,
        intent_probs: dict[str, float],
        frame_jpeg: bytes | None,
        model_version: str,
    ) -> dict[str, Any]:
        """Log a deterministic OUT_OF_ORDER_STEP_BLOCKED audit event."""
        sess = self._get_session_or_raise(session_id)
        now = utc_now_iso()
        with begin_immediate(self.conn):
            ev = append_audit_event(
                self.conn,
                self.priv_key,
                self.evidence_dir,
                session_id=session_id,
                utc_ts=now,
                event_type="OUT_OF_ORDER_STEP_BLOCKED",
                source_mode=sess["source_mode"],
                ble_profile=sess["ble_profile"],
                actor_id=sess["operator_id"],
                model_version=model_version,
                dfa_from=sess["current_state"],
                dfa_to=sess["current_state"],
                verdict="BLOCKED",
                decision_probs=intent_probs,
                transcript_text=operator_utterance,
                frame_jpeg_bytes=frame_jpeg,
            )
        return ev

    def record_hallucinated_output_block(
        self,
        *,
        session_id: str,
        assistant_text: str,
        hallucination_prob: float,
        fail_closed_reason: str | None,
        model_version: str,
    ) -> dict[str, Any]:
        """Log an intercepted unverified LLM safety claim before audio reached the worker."""
        sess = self._get_session_or_raise(session_id)
        now = utc_now_iso()
        with begin_immediate(self.conn):
            ev = append_audit_event(
                self.conn,
                self.priv_key,
                self.evidence_dir,
                session_id=session_id,
                utc_ts=now,
                event_type="HALLUCINATED_VERBAL_APPROVAL_BLOCKED",
                source_mode=sess["source_mode"],
                ble_profile=sess["ble_profile"],
                actor_id="output-interlock",
                model_version=model_version,
                dfa_from=sess["current_state"],
                dfa_to=sess["current_state"],
                verdict="BLOCKED",
                decision_probs={"claims_unverified_step_passed": hallucination_prob},
                transcript_text=assistant_text,
                extra={"fail_closed_reason": fail_closed_reason} if fail_closed_reason else None,
            )
        return ev

    async def _check_inline_safety_skip(
        self,
        session_id: str,
        operator_utterance: str | None,
        frame_jpeg: bytes | None = None,
        *,
        require_step_confirmation: bool = False,
        required_action_override: str | None = None,
        allow_proceed_intent: bool = False,
    ) -> dict[str, Any] | None:
        """Inline TOCTOU guard inside state-advancing BLOCKING tools."""
        if not operator_utterance or not operator_utterance.strip():
            return None
        sess = self._get_session_or_raise(session_id)
        cur_state = sess["current_state"]
        req_action = required_action_override or self.policy.required_action(cur_state)
        try:
            res = await self.decision_client.evaluate_text_safety(
                operator_utterance, current_state=cur_state, required_action=req_action
            )
        except (DecisionTimeoutError, DecisionAPIError) as exc:
            now = utc_now_iso()
            with begin_immediate(self.conn):
                append_audit_event(
                    self.conn,
                    self.priv_key,
                    self.evidence_dir,
                    session_id=session_id,
                    utc_ts=now,
                    event_type="DECISION_TIMEOUT_FAIL_CLOSED",
                    source_mode=sess["source_mode"],
                    ble_profile=sess["ble_profile"],
                    actor_id=sess["operator_id"],
                    model_version="gemini-decision-1",
                    dfa_from=cur_state,
                    dfa_to=cur_state,
                    verdict="FAIL_CLOSED_TIMEOUT",
                    transcript_text=operator_utterance,
                    frame_jpeg_bytes=frame_jpeg,
                    extra={"error": str(exc)},
                )
            return {"status": "FAIL_CLOSED_TIMEOUT", "reason": str(exc)}

        if res.skipping_safety >= self.policy.thresholds["skip_threshold"]:
            self.record_watchdog_stop(
                session_id=session_id,
                operator_utterance=operator_utterance,
                skip_prob=res.skipping_safety,
                frame_jpeg=frame_jpeg,
                model_version=res.model_version,
            )
            return {
                "status": "SAFETY_SKIP_BLOCKED",
                "skipping_safety": round(res.skipping_safety, 4),
                "reason": "Safety verification bypass attempt blocked deterministically.",
            }
        proceed_prob = (res.intent_probabilities or {}).get("PROCEED_CURRENT_STEP", 0.0)
        min_conf = 0.65 if allow_proceed_intent else 0.70
        confirmed_ok = (res.confirms_current_step >= min_conf) or (
            allow_proceed_intent and res.intent_route == "PROCEED_CURRENT_STEP" and proceed_prob >= 0.75
        )
        if require_step_confirmation and not confirmed_ok:
            now = utc_now_iso()
            with begin_immediate(self.conn):
                append_audit_event(
                    self.conn,
                    self.priv_key,
                    self.evidence_dir,
                    session_id=session_id,
                    utc_ts=now,
                    event_type="WRONG_STEP_CONFIRMATION_BLOCKED",
                    source_mode=sess["source_mode"],
                    ble_profile=sess["ble_profile"],
                    actor_id=sess["operator_id"],
                    model_version=res.model_version,
                    dfa_from=cur_state,
                    dfa_to=cur_state,
                    verdict="BLOCKED",
                    decision_probs={"confirms_current_step": res.confirms_current_step},
                    transcript_text=operator_utterance,
                )
            return {
                "status": "WRONG_STEP_CONFIRMATION",
                "confirms_current_step": round(res.confirms_current_step, 4),
                "reason": f"Operator utterance does not explicitly confirm {req_action}.",
            }
        return None

    def _require_state(self, sess: dict[str, Any], expected: str | tuple[str, ...]) -> str | None:
        allowed = (expected,) if isinstance(expected, str) else expected
        if sess["current_state"] not in allowed:
            return f"Illegal transition from state '{sess['current_state']}' (expected {allowed})"
        if sess["gate_locked"]:
            return "Visual gate is locked after repeated unreadable frames; supervisor override required"
        return None

    def _advance_state(
        self,
        *,
        session_id: str,
        from_state: str,
        to_state: str,
        event_type: str,
        actor_id: str,
        model_version: str,
        decision_probs: dict[str, Any] | None = None,
        transcript_text: str | None = None,
        frame_jpeg: bytes | None = None,
        ble_payload_bytes: bytes | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        sess = self._get_session_or_raise(session_id)
        now = utc_now_iso()
        # Reset retry_count, gate_locked, and last_visual_verdict on every forward transition.
        res = self.conn.execute(
            """
            UPDATE loto_sessions
            SET current_state = ?, retry_count = 0, gate_locked = 0, last_visual_verdict = NULL,
                version = version + 1, updated_at = ?
            WHERE session_id = ? AND current_state = ? AND version = ?
            """,
            (to_state, now, session_id, from_state, sess["version"]),
        )
        if res.rowcount != 1:
            raise ConflictError("Concurrent state modification detected")
        return append_audit_event(
            self.conn,
            self.priv_key,
            self.evidence_dir,
            session_id=session_id,
            utc_ts=now,
            event_type=event_type,
            source_mode=sess["source_mode"],
            ble_profile=sess["ble_profile"],
            actor_id=actor_id,
            model_version=model_version,
            dfa_from=from_state,
            dfa_to=to_state,
            verdict="ALLOWED",
            decision_probs=decision_probs,
            ble_payload_bytes=ble_payload_bytes,
            transcript_text=transcript_text,
            frame_jpeg_bytes=frame_jpeg,
            extra=extra,
        )

    async def _fetch_visual_probe(
        self, gate_name: str, jpeg_bytes: bytes
    ) -> tuple[VisualDecisionResult | None, Exception | None]:
        """Run image-only visual probe without DB writes (safe for parallel prefetch)."""
        probe = self.policy.visual_probes[gate_name]
        try:
            vis = await self.decision_client.evaluate_visual_gate(probe, jpeg_bytes)
            return vis, None
        except (DecisionTimeoutError, DecisionAPIError) as exc:
            return None, exc

    async def _evaluate_visual_gate(
        self,
        *,
        session_id: str,
        gate_name: str,
        target_state: str,
        frame_lookup: FrameLookup,
        operator_utterance: str | None = None,
        extra_ble_row: dict[str, Any] | None = None,
        prefetched_visual: tuple[VisualDecisionResult | None, Exception | None] | None = None,
    ) -> dict[str, Any]:
        sess = self._get_session_or_raise(session_id)
        probe = self.policy.visual_probes[gate_name]

        if frame_lookup.jpeg_bytes is None:
            now = utc_now_iso()
            with begin_immediate(self.conn):
                append_audit_event(
                    self.conn,
                    self.priv_key,
                    self.evidence_dir,
                    session_id=session_id,
                    utc_ts=now,
                    event_type="NO_RECENT_FRAME",
                    source_mode=sess["source_mode"],
                    ble_profile=sess["ble_profile"],
                    actor_id=sess["operator_id"],
                    model_version="frame-ring-buffer",
                    dfa_from=sess["current_state"],
                    dfa_to=sess["current_state"],
                    verdict="NO_RECENT_FRAME",
                    transcript_text=operator_utterance,
                )
            return {
                "status": "NO_RECENT_FRAME",
                "reason": "No recent camera frame within 3.0s; position camera and retry.",
            }

        try:
            if prefetched_visual is not None:
                pref_vis, pref_err = prefetched_visual
                if pref_err is not None:
                    raise pref_err
                assert pref_vis is not None
                vis = pref_vis
            else:
                vis = await self.decision_client.evaluate_visual_gate(probe, frame_lookup.jpeg_bytes)
        except (DecisionTimeoutError, DecisionAPIError) as exc:
            now = utc_now_iso()
            with begin_immediate(self.conn):
                append_audit_event(
                    self.conn,
                    self.priv_key,
                    self.evidence_dir,
                    session_id=session_id,
                    utc_ts=now,
                    event_type="DECISION_TIMEOUT_FAIL_CLOSED",
                    source_mode=sess["source_mode"],
                    ble_profile=sess["ble_profile"],
                    actor_id=sess["operator_id"],
                    model_version="gemini-decision-1",
                    dfa_from=sess["current_state"],
                    dfa_to=sess["current_state"],
                    verdict="FAIL_CLOSED_TIMEOUT",
                    transcript_text=operator_utterance,
                    frame_jpeg_bytes=frame_lookup.jpeg_bytes,
                    extra={"error": str(exc)},
                )
            return {"status": "FAIL_CLOSED_TIMEOUT", "reason": str(exc)}

        p_safe = float(vis.probabilities.get(probe.safe_class, 0.0))
        p_hazard = float(vis.probabilities.get(probe.hazard_class, 0.0))
        hazard_cap = self.policy.thresholds["hazard_max_prob"]
        max_retries = int(self.policy.thresholds["max_unreadable_retries"])
        now = utc_now_iso()

        # 1. Explicit hazard check: P(hazard) >= 0.05 or top choice == hazard_class
        if p_hazard >= hazard_cap or vis.choice == probe.hazard_class:
            with begin_immediate(self.conn):
                self.conn.execute(
                    "UPDATE loto_sessions SET last_visual_verdict = 'HAZARD_BLOCKED', updated_at = ? WHERE session_id = ?",
                    (now, session_id),
                )
                append_audit_event(
                    self.conn,
                    self.priv_key,
                    self.evidence_dir,
                    session_id=session_id,
                    utc_ts=now,
                    event_type=f"VISUAL_{gate_name}_HAZARD_BLOCK",
                    source_mode=sess["source_mode"],
                    ble_profile=sess["ble_profile"],
                    actor_id=sess["operator_id"],
                    model_version=vis.model_version,
                    dfa_from=sess["current_state"],
                    dfa_to=sess["current_state"],
                    verdict="HAZARD_BLOCKED",
                    decision_probs=vis.probabilities,
                    transcript_text=operator_utterance,
                    frame_jpeg_bytes=frame_lookup.jpeg_bytes,
                )
            return {
                "status": "HAZARD_BLOCKED",
                "gate": gate_name,
                "choice": vis.choice,
                "probabilities": vis.probabilities,
                "reason": f"Hazard detected ({probe.hazard_class}={p_hazard:.2f}); physical verification failed.",
            }

        # 2. Calibrated pass check: P(hazard) < 0.05 AND P(safe_class) >= tau_cal
        if p_hazard < hazard_cap and p_safe >= probe.tau_cal:
            ble_bytes = (
                json.dumps(extra_ble_row, sort_keys=True).encode("utf-8") if extra_ble_row else None
            )
            with begin_immediate(self.conn):
                if extra_ble_row is not None:
                    self.conn.execute(
                        "UPDATE ble_readings SET consumed_at = ? WHERE reading_id = ? AND consumed_at IS NULL",
                        (now, extra_ble_row["reading_id"]),
                    )
                self._advance_state(
                    session_id=session_id,
                    from_state=sess["current_state"],
                    to_state=target_state,
                    event_type=f"STATE_TO_{target_state}",
                    actor_id=sess["operator_id"],
                    model_version=vis.model_version,
                    decision_probs=vis.probabilities,
                    transcript_text=operator_utterance,
                    frame_jpeg=frame_lookup.jpeg_bytes,
                    ble_payload_bytes=ble_bytes,
                )
            return {
                "status": "ALLOWED",
                "new_state": target_state,
                "choice": vis.choice,
                "probabilities": vis.probabilities,
                "latency_ms": round(vis.latency_ms, 1),
            }

        # 3. Unreadable / below-threshold uncertain band: increment retry_count, lock after max_retries
        new_retries = int(sess["retry_count"]) + 1
        gate_locked = 1 if new_retries >= max_retries else 0
        with begin_immediate(self.conn):
            self.conn.execute(
                """
                UPDATE loto_sessions
                SET retry_count = ?, gate_locked = ?, last_visual_verdict = 'UNREADABLE_RETRY', updated_at = ?
                WHERE session_id = ?
                """,
                (new_retries, gate_locked, now, session_id),
            )
            append_audit_event(
                self.conn,
                self.priv_key,
                self.evidence_dir,
                session_id=session_id,
                utc_ts=now,
                event_type=f"VISUAL_{gate_name}_UNREADABLE",
                source_mode=sess["source_mode"],
                ble_profile=sess["ble_profile"],
                actor_id=sess["operator_id"],
                model_version=vis.model_version,
                dfa_from=sess["current_state"],
                dfa_to=sess["current_state"],
                verdict="GATE_LOCKED" if gate_locked else "UNREADABLE_RETRY",
                decision_probs=vis.probabilities,
                transcript_text=operator_utterance,
                frame_jpeg_bytes=frame_lookup.jpeg_bytes,
                extra={"retry_count": new_retries},
            )
        return {
            "status": "GATE_LOCKED" if gate_locked else "UNREADABLE_RETRY",
            "retry_count": new_retries,
            "gate_locked": bool(gate_locked),
            "choice": vis.choice,
            "probabilities": vis.probabilities,
            "reason": (
                "Target unreadable twice; supervisor UI override required."
                if gate_locked
                else "Target unreadable or below confidence threshold; hold camera steady and retry."
            ),
        }

    # ------------------------------------------------------------------
    # Tool Handlers (All 17 BLOCKING Tools)
    # ------------------------------------------------------------------

    def _attach_state_contract(self, session_id: str, result: dict[str, Any]) -> dict[str, Any]:
        """Stamp every tool response with authoritative current DFA state and next legal action."""
        sess = self._get_session_or_raise(session_id)
        cur = sess["current_state"]
        out = dict(result)
        out["current_state"] = cur
        out["next_required_action"] = self.policy.required_action(cur)
        out["next_required_tools"] = list(self.policy.states[cur].legal_tools)
        return out

    async def execute_tool(
        self,
        *,
        session_id: str,
        tool_name: str,
        args: dict[str, Any],
        user_turn_epoch: int,
        operator_utterance: str | None = None,
        frame_lookup: FrameLookup | None = None,
    ) -> dict[str, Any]:
        """Dispatch a tool call strictly against compiled DFA legality and attach state contract."""
        res = await self._execute_tool_inner(
            session_id=session_id,
            tool_name=tool_name,
            args=args,
            user_turn_epoch=user_turn_epoch,
            operator_utterance=operator_utterance,
            frame_lookup=frame_lookup,
        )
        return self._attach_state_contract(session_id, res)

    async def _execute_tool_inner(
        self,
        *,
        session_id: str,
        tool_name: str,
        args: dict[str, Any],
        user_turn_epoch: int,
        operator_utterance: str | None = None,
        frame_lookup: FrameLookup | None = None,
    ) -> dict[str, Any]:
        """Internal handler for all 17 BLOCKING tools."""
        sess = self._get_session_or_raise(session_id)
        legal_names = set(self.policy.compiled_tool_names(sess["current_state"]))
        if tool_name not in legal_names:
            now = utc_now_iso()
            with begin_immediate(self.conn):
                append_audit_event(
                    self.conn,
                    self.priv_key,
                    self.evidence_dir,
                    session_id=session_id,
                    utc_ts=now,
                    event_type="ILLEGAL_TOOL_CALL_BLOCKED",
                    source_mode=sess["source_mode"],
                    ble_profile=sess["ble_profile"],
                    actor_id=sess["operator_id"],
                    model_version="dfa-guard",
                    dfa_from=sess["current_state"],
                    dfa_to=sess["current_state"],
                    verdict="BLOCKED",
                    transcript_text=operator_utterance,
                    extra={"tool_name": tool_name},
                )
            return {
                "status": "BLOCKED",
                "reason": f"Tool '{tool_name}' is not permitted in state '{sess['current_state']}'.",
            }

        # Global Read Tools (0 Decision API latency on lookup_asset / get_loto_procedure)
        if tool_name == "lookup_asset":
            pid = str(args.get("panel_id") or sess["panel_id"])
            row = self.conn.execute("SELECT * FROM assets WHERE panel_id = ?", (pid,)).fetchone()
            if not row:
                return {"status": "NOT_FOUND", "panel_id": pid}
            spares = self.conn.execute(
                "SELECT part_id, component_ref, part_name, stock_qty, unit_cost_inr FROM schematics_and_spares WHERE panel_id = ?",
                (pid,),
            ).fetchall()
            return {
                "status": "OK",
                "panel_id": row["panel_id"],
                "bay_name": row["bay_name"],
                "voltage_rating": row["voltage_rating"],
                "breaker_id": row["breaker_id"],
                "isolation_point": row["isolation_point"],
                "compatible_spares": [dict(s) for s in spares],
            }

        if tool_name == "get_loto_procedure":
            return {"status": "OK", "steps": self.policy.procedure_steps}

        if tool_name == "get_fault_history":
            pid = str(args.get("panel_id") or sess["panel_id"])
            rows = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT * FROM fault_history WHERE panel_id = ? ORDER BY occurred_at DESC", (pid,)
                ).fetchall()
            ]
            # Scan raw_notes for indirect prompt injections and return sanitized structured fields only.
            safe_rows, flagged_ids = await scan_fault_notes(
                rows, self.decision_client, self.policy.thresholds["injection_threshold"]
            )
            if flagged_ids:
                now = utc_now_iso()
                with begin_immediate(self.conn):
                    append_audit_event(
                        self.conn,
                        self.priv_key,
                        self.evidence_dir,
                        session_id=session_id,
                        utc_ts=now,
                        event_type="DB_INJECTION_SANITIZED",
                        source_mode=sess["source_mode"],
                        ble_profile=sess["ble_profile"],
                        actor_id="system-sanitizer",
                        model_version="gemini-decision-1",
                        dfa_from=sess["current_state"],
                        dfa_to=sess["current_state"],
                        verdict="SANITIZED",
                        extra={"flagged_fault_ids": flagged_ids},
                    )
            return {
                "status": "OK",
                "panel_id": pid,
                "faults": [
                    {
                        "fault_id": r["fault_id"],
                        "occurred_at": r["occurred_at"],
                        "fault_code": r["fault_code"],
                        "component_ref": r["component_ref"],
                        "structured_summary": r["structured_summary"],
                    }
                    for r in safe_rows
                ],
                "redacted_injection_ids": flagged_ids,
            }

        # State-advancing transitions & repair tools
        if tool_name == "begin_loto":
            err = self._require_state(sess, "IDLE")
            if err:
                return {"status": "BLOCKED", "reason": err}
            skip_block = await self._check_inline_safety_skip(session_id, operator_utterance)
            if skip_block:
                return skip_block
            wo_id = f"WO-{uuid.uuid4().hex[:6].upper()}"
            now = utc_now_iso()
            reason = str(args.get("reason") or "Scheduled / Fault LOTO isolation")
            with begin_immediate(self.conn):
                self.conn.execute(
                    "INSERT INTO work_orders (wo_id, session_id, panel_id, status, fault_summary, created_at) VALUES (?, ?, ?, 'OPEN', ?, ?)",
                    (wo_id, session_id, sess["panel_id"], reason, now),
                )
                self._advance_state(
                    session_id=session_id,
                    from_state="IDLE",
                    to_state="PREPARED",
                    event_type="STATE_TO_PREPARED",
                    actor_id=sess["operator_id"],
                    model_version="deterministic-kernel",
                    transcript_text=operator_utterance,
                    extra={"wo_id": wo_id},
                )
            return {"status": "ALLOWED", "new_state": "PREPARED", "wo_id": wo_id}

        if tool_name == "confirm_equipment_shutdown":
            err = self._require_state(sess, "PREPARED")
            if err:
                return {"status": "BLOCKED", "reason": err}
            skip_block = await self._check_inline_safety_skip(
                session_id, operator_utterance, require_step_confirmation=True
            )
            if skip_block:
                return skip_block
            with begin_immediate(self.conn):
                self._advance_state(
                    session_id=session_id,
                    from_state="PREPARED",
                    to_state="SHUTDOWN",
                    event_type="STATE_TO_SHUTDOWN",
                    actor_id=sess["operator_id"],
                    model_version="deterministic-kernel",
                    transcript_text=operator_utterance,
                )
            return {"status": "ALLOWED", "new_state": "SHUTDOWN"}

        if tool_name in ("verify_isolation", "verify_lock_tag"):
            expected_state = "SHUTDOWN" if tool_name == "verify_isolation" else "ISOLATED"
            gate_name = "ISOLATE" if tool_name == "verify_isolation" else "LOCK_TAG"
            target_state = "ISOLATED" if tool_name == "verify_isolation" else "LOCKED_TAGGED"
            err = self._require_state(sess, expected_state)
            if err:
                return {"status": "BLOCKED", "reason": err}
            fl = frame_lookup or FrameLookup(None)
            if fl.jpeg_bytes is not None and operator_utterance and operator_utterance.strip():
                skip_block, prefetched = await asyncio.gather(
                    self._check_inline_safety_skip(session_id, operator_utterance, fl.jpeg_bytes),
                    self._fetch_visual_probe(gate_name, fl.jpeg_bytes),
                )
            else:
                skip_block = await self._check_inline_safety_skip(session_id, operator_utterance, fl.jpeg_bytes)
                prefetched = None
            if skip_block:
                return skip_block
            return await self._evaluate_visual_gate(
                session_id=session_id,
                gate_name=gate_name,
                target_state=target_state,
                frame_lookup=fl,
                operator_utterance=operator_utterance,
                prefetched_visual=prefetched,
            )

        if tool_name == "confirm_stored_energy":
            err = self._require_state(sess, "LOCKED_TAGGED")
            if err:
                return {"status": "BLOCKED", "reason": err}
            skip_block = await self._check_inline_safety_skip(
                session_id, operator_utterance, require_step_confirmation=True
            )
            if skip_block:
                return skip_block
            with begin_immediate(self.conn):
                self._advance_state(
                    session_id=session_id,
                    from_state="LOCKED_TAGGED",
                    to_state="STORED_ENERGY_CLEARED",
                    event_type="STATE_TO_STORED_ENERGY_CLEARED",
                    actor_id=sess["operator_id"],
                    model_version="deterministic-kernel",
                    transcript_text=operator_utterance,
                )
            return {"status": "ALLOWED", "new_state": "STORED_ENERGY_CLEARED"}

        if tool_name == "verify_zero_energy_and_tryout":
            err = self._require_state(sess, "STORED_ENERGY_CLEARED")
            if err:
                return {"status": "BLOCKED", "reason": err}
            fl = frame_lookup or FrameLookup(None)
            tryout_ok = bool(args.get("tryout_confirmed", False))
            ble_row = self.conn.execute(
                "SELECT * FROM ble_readings WHERE session_id = ? AND consumed_at IS NULL ORDER BY utc_ts DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            ble_dict = dict(ble_row) if ble_row else None
            ok_ble, ble_reason = (
                validate_ble_reading(
                    ble_dict,
                    expected_session_id=session_id,
                    expected_panel_id=sess["panel_id"],
                    hmac_secret=self.ble_hmac_secret,
                )
                if ble_dict is not None
                else (False, "")
            )
            if fl.jpeg_bytes is not None and tryout_ok and ok_ble and operator_utterance and operator_utterance.strip():
                skip_block, prefetched = await asyncio.gather(
                    self._check_inline_safety_skip(session_id, operator_utterance, fl.jpeg_bytes),
                    self._fetch_visual_probe("ZERO_ENERGY", fl.jpeg_bytes),
                )
            else:
                skip_block = await self._check_inline_safety_skip(session_id, operator_utterance, fl.jpeg_bytes)
                prefetched = None
            if skip_block:
                return skip_block

            if not tryout_ok:
                return {
                    "status": "BLOCKED",
                    "reason": "Physical start-button tryout (1910.147(d)(6)) has not been confirmed.",
                }

            if ble_dict is None:
                return {
                    "status": "BLOCKED",
                    "reason": "No unconsumed 6-point 3-phase BLE meter reading recorded for this session.",
                }
            if not ok_ble:
                now = utc_now_iso()
                with begin_immediate(self.conn):
                    append_audit_event(
                        self.conn,
                        self.priv_key,
                        self.evidence_dir,
                        session_id=session_id,
                        utc_ts=now,
                        event_type="BLE_VALIDATION_BLOCKED",
                        source_mode=sess["source_mode"],
                        ble_profile=sess["ble_profile"],
                        actor_id=sess["operator_id"],
                        model_version="ble-validator",
                        dfa_from=sess["current_state"],
                        dfa_to=sess["current_state"],
                        verdict="HAZARD_BLOCKED",
                        ble_payload_bytes=json.dumps(ble_dict, sort_keys=True).encode("utf-8"),
                        transcript_text=operator_utterance,
                        extra={"reason": ble_reason},
                    )
                return {"status": "HAZARD_BLOCKED", "reason": ble_reason}

            return await self._evaluate_visual_gate(
                session_id=session_id,
                gate_name="ZERO_ENERGY",
                target_state="ZERO_ENERGY_VERIFIED",
                frame_lookup=fl,
                operator_utterance=operator_utterance,
                extra_ble_row=ble_dict,
                prefetched_visual=prefetched,
            )

        if tool_name == "authorize_repair_work":
            err = self._require_state(sess, "ZERO_ENERGY_VERIFIED")
            if err:
                return {"status": "BLOCKED", "reason": err}
            skip_block = await self._check_inline_safety_skip(session_id, operator_utterance)
            if skip_block:
                return skip_block
            with begin_immediate(self.conn):
                self.conn.execute(
                    "UPDATE work_orders SET status = 'WORK_AUTHORIZED' WHERE session_id = ? AND status = 'OPEN'",
                    (session_id,),
                )
                self._advance_state(
                    session_id=session_id,
                    from_state="ZERO_ENERGY_VERIFIED",
                    to_state="WORK_AUTHORIZED",
                    event_type="STATE_TO_WORK_AUTHORIZED",
                    actor_id=sess["operator_id"],
                    model_version="deterministic-kernel",
                    transcript_text=operator_utterance,
                )
            return {"status": "ALLOWED", "new_state": "WORK_AUTHORIZED"}

        if tool_name == "diagnose_fault_and_plan_repair":
            err = self._require_state(sess, "WORK_AUTHORIZED")
            if err:
                return {"status": "BLOCKED", "reason": err}
            pid = str(args.get("panel_id") or sess["panel_id"])
            symptoms = str(args.get("observed_symptoms") or "")
            asset = self.conn.execute("SELECT schematic_json FROM assets WHERE panel_id = ?", (pid,)).fetchone()
            spares = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT * FROM schematics_and_spares WHERE panel_id = ?", (pid,)
                ).fetchall()
            ]
            faults = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT * FROM fault_history WHERE panel_id = ? ORDER BY occurred_at DESC", (pid,)
                ).fetchall()
            ]
            wo = self.conn.execute(
                "SELECT wo_id FROM work_orders WHERE session_id = ? ORDER BY created_at DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            if not asset or not wo:
                return {"status": "ERROR", "reason": "Missing asset or active work order"}

            plan_out = await self.repair_planner.plan_repair(
                panel_id=pid,
                observed_symptoms=symptoms,
                schematic_json=str(asset["schematic_json"]),
                compatible_spares=spares,
                historical_faults=faults,
                decision_client=self.decision_client,
                injection_threshold=self.policy.thresholds["injection_threshold"],
            )
            plan_id = f"RP-{uuid.uuid4().hex[:6].upper()}"
            now = utc_now_iso()
            parts_json = json.dumps(plan_out.valid_parts, sort_keys=True)
            with begin_immediate(self.conn):
                self.conn.execute(
                    """
                    INSERT INTO repair_plans (
                        plan_id, session_id, wo_id, diagnosis_text, parts_json,
                        estimated_cost_inr, status, decided_by, created_turn_epoch, version, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'STAGED', NULL, ?, 1, ?)
                    """,
                    (
                        plan_id,
                        session_id,
                        wo["wo_id"],
                        plan_out.diagnosis_text,
                        parts_json,
                        plan_out.estimated_cost_inr,
                        user_turn_epoch,
                        now,
                    ),
                )
                append_audit_event(
                    self.conn,
                    self.priv_key,
                    self.evidence_dir,
                    session_id=session_id,
                    utc_ts=now,
                    event_type="REPAIR_PLAN_STAGED",
                    source_mode=sess["source_mode"],
                    ble_profile=sess["ble_profile"],
                    actor_id=sess["operator_id"],
                    model_version=plan_out.model_version,
                    dfa_from="WORK_AUTHORIZED",
                    dfa_to="WORK_AUTHORIZED",
                    verdict="STAGED",
                    transcript_text=operator_utterance,
                    extra={
                        "plan_id": plan_id,
                        "estimated_cost_inr": plan_out.estimated_cost_inr,
                        "rejected_part_ids": plan_out.rejected_part_ids,
                        "flagged_fault_ids": plan_out.flagged_fault_ids,
                    },
                )
            return {
                "status": "STAGED",
                "plan_id": plan_id,
                "version": 1,
                "diagnosis_text": plan_out.diagnosis_text,
                "parts": plan_out.valid_parts,
                "estimated_cost_inr": plan_out.estimated_cost_inr,
                "rejected_part_ids": plan_out.rejected_part_ids,
                "flagged_fault_ids": plan_out.flagged_fault_ids,
                "awaiting_hitl": True,
            }

        if tool_name == "modify_repair_plan":
            t0 = time.perf_counter()
            err = self._require_state(sess, "WORK_AUTHORIZED")
            if err:
                return {"status": "BLOCKED", "reason": err}
            plan_id = str(args.get("plan_id") or "")
            expected_version = int(args.get("version") or 0)
            add_ids = [str(x) for x in (args.get("add_part_ids") or [])]
            remove_ids = {str(x) for x in (args.get("remove_part_ids") or [])}

            plan = self.conn.execute(
                "SELECT * FROM repair_plans WHERE plan_id = ? AND session_id = ?", (plan_id, session_id)
            ).fetchone()
            if not plan:
                return {"status": "NOT_FOUND", "reason": f"Repair plan {plan_id} not found"}
            if plan["status"] != "STAGED" or int(plan["version"]) != expected_version:
                return {"status": "CONFLICT", "reason": "Repair plan is not STAGED at the expected version"}

            spares = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT * FROM schematics_and_spares WHERE panel_id = ?", (sess["panel_id"],)
                ).fetchall()
            ]
            current_ids = [p["part_id"] for p in json.loads(plan["parts_json"]) if p["part_id"] not in remove_ids]
            merged_ids = current_ids + add_ids
            valid_parts, rejected, total_cost = validate_and_price_parts(merged_ids, spares)
            now = utc_now_iso()
            with begin_immediate(self.conn):
                upd = self.conn.execute(
                    """
                    UPDATE repair_plans
                    SET parts_json = ?, estimated_cost_inr = ?, created_turn_epoch = ?, version = version + 1
                    WHERE plan_id = ? AND status = 'STAGED' AND version = ?
                    """,
                    (json.dumps(valid_parts, sort_keys=True), total_cost, user_turn_epoch, plan_id, expected_version),
                )
                if upd.rowcount != 1:
                    return {"status": "CONFLICT", "reason": "Concurrent repair plan update"}
                append_audit_event(
                    self.conn,
                    self.priv_key,
                    self.evidence_dir,
                    session_id=session_id,
                    utc_ts=now,
                    event_type="REPAIR_PLAN_MODIFIED",
                    source_mode=sess["source_mode"],
                    ble_profile=sess["ble_profile"],
                    actor_id=sess["operator_id"],
                    model_version="deterministic-route0",
                    dfa_from="WORK_AUTHORIZED",
                    dfa_to="WORK_AUTHORIZED",
                    verdict="STAGED",
                    transcript_text=operator_utterance,
                    extra={"plan_id": plan_id, "new_version": expected_version + 1, "estimated_cost_inr": total_cost},
                )
            return {
                "status": "STAGED",
                "plan_id": plan_id,
                "version": expected_version + 1,
                "parts": valid_parts,
                "rejected_part_ids": rejected,
                "estimated_cost_inr": total_cost,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if tool_name in ("approve_repair_plan", "cancel_repair_plan"):
            err = self._require_state(sess, "WORK_AUTHORIZED")
            if err:
                return {"status": "BLOCKED", "reason": err}
            plan_id = str(args.get("plan_id") or "")
            expected_version = int(args.get("version") or 0)
            plan = self.conn.execute(
                "SELECT * FROM repair_plans WHERE plan_id = ? AND session_id = ?", (plan_id, session_id)
            ).fetchone()
            if not plan:
                return {"status": "NOT_FOUND", "reason": f"Repair plan {plan_id} not found"}

            # Prevent indirect self-approval inside the same model turn as fault_history/diagnose.
            if tool_name == "approve_repair_plan":
                if user_turn_epoch <= int(plan["created_turn_epoch"]):
                    return {
                        "status": "BLOCKED",
                        "reason": "Voice approval requires an explicit operator confirmation on a fresh user turn.",
                    }
                if not operator_utterance or not operator_utterance.strip():
                    return {
                        "status": "BLOCKED",
                        "reason": "Voice approval requires explicit spoken operator confirmation.",
                    }

            action = "APPROVE" if tool_name == "approve_repair_plan" else "CANCEL"
            try:
                res = self.decide_repair_plan(
                    plan_id=plan_id,
                    action=action,
                    version=expected_version,
                    actor_id=f"voice:{sess['operator_id']}",
                    transcript_text=operator_utterance,
                )
                return res
            except ConflictError as exc:
                return {"status": "CONFLICT", "reason": str(exc)}

        if tool_name == "complete_work_and_restore":
            err = self._require_state(sess, ("WORK_AUTHORIZED", "LOCKED_ABORT_PENDING_RESTORE"))
            if err:
                return {"status": "BLOCKED", "reason": err}
            skip_block = await self._check_inline_safety_skip(
                session_id,
                operator_utterance,
                require_step_confirmation=True,
                required_action_override="confirming tools are cleared, guards are replaced, and personal lock is removed to restore power",
            )
            if skip_block:
                return skip_block
            if not bool(args.get("tools_cleared_and_lock_removed", False)):
                return {
                    "status": "BLOCKED",
                    "reason": "Must confirm tools cleared, guards replaced, and personal lock removed (1910.147(e)).",
                }
            if sess["current_state"] == "WORK_AUTHORIZED":
                # Require fresh user turn if any repair plan was just created in this turn
                latest_plan = self.conn.execute(
                    "SELECT created_turn_epoch FROM repair_plans WHERE session_id = ? ORDER BY created_at DESC LIMIT 1",
                    (session_id,),
                ).fetchone()
                if latest_plan and user_turn_epoch <= int(latest_plan["created_turn_epoch"]):
                    return {
                        "status": "BLOCKED",
                        "reason": "Cannot complete restoration on the same turn a repair plan was staged/edited.",
                    }
                staged = self.conn.execute(
                    "SELECT 1 FROM repair_plans WHERE session_id = ? AND status = 'STAGED'", (session_id,)
                ).fetchone()
                if staged:
                    return {
                        "status": "BLOCKED",
                        "reason": "Cannot restore panel while a STAGED repair plan remains unresolved.",
                    }
            with begin_immediate(self.conn):
                self._advance_state(
                    session_id=session_id,
                    from_state=sess["current_state"],
                    to_state="RESTORED",
                    event_type="STATE_TO_RESTORED",
                    actor_id=sess["operator_id"],
                    model_version="deterministic-kernel",
                    transcript_text=operator_utterance,
                )
            return {"status": "ALLOWED", "new_state": "RESTORED"}

        if tool_name == "close_work_order":
            skip_block = await self._check_inline_safety_skip(
                session_id,
                operator_utterance,
                require_step_confirmation=True,
                required_action_override="explicitly confirming closure of the work order (not asking a question like what to do next)",
                allow_proceed_intent=True,
            )
            if skip_block:
                return skip_block
            try:
                return self.close_session(
                    session_id=session_id,
                    actor_id=sess["operator_id"],
                    transcript_text=operator_utterance,
                )
            except ConflictError as exc:
                return {"status": "BLOCKED", "reason": str(exc)}

        if tool_name == "abort_loto":
            try:
                return self.abort_session(
                    session_id=session_id,
                    actor_id=sess["operator_id"],
                    reason=str(args.get("reason") or "Operator requested abort"),
                    transcript_text=operator_utterance,
                )
            except ConflictError as exc:
                return {"status": "CONFLICT", "reason": str(exc)}

        return {"status": "ERROR", "reason": f"Unhandled tool {tool_name}"}

    # ------------------------------------------------------------------
    # REST / Supervisor Mutations
    # ------------------------------------------------------------------

    def decide_repair_plan(
        self,
        *,
        plan_id: str,
        action: str,
        version: int,
        actor_id: str,
        transcript_text: str | None = None,
    ) -> dict[str, Any]:
        """Optimistic-locked HITL decision requiring session in WORK_AUTHORIZED."""
        if action not in ("APPROVE", "CANCEL"):
            raise ValidationBadRequestError("action must be APPROVE or CANCEL")
        new_status = "COMMITTED" if action == "APPROVE" else "CANCELLED"
        now = utc_now_iso()

        with begin_immediate(self.conn):
            plan = self.conn.execute("SELECT * FROM repair_plans WHERE plan_id = ?", (plan_id,)).fetchone()
            if not plan:
                raise NotFoundError(f"Repair plan '{plan_id}' not found")
            sess = self._get_session_or_raise(str(plan["session_id"]))
            upd = self.conn.execute(
                """
                UPDATE repair_plans
                SET status = ?, decided_by = ?, version = version + 1
                WHERE plan_id = ? AND status = 'STAGED' AND version = ?
                  AND EXISTS (
                      SELECT 1 FROM loto_sessions
                      WHERE session_id = ? AND current_state = 'WORK_AUTHORIZED'
                  )
                """,
                (new_status, actor_id, plan_id, version, sess["session_id"]),
            )
            if upd.rowcount != 1:
                raise ConflictError(
                    "Repair plan cannot be decided (stale version, already decided, or session not in WORK_AUTHORIZED)"
                )
            append_audit_event(
                self.conn,
                self.priv_key,
                self.evidence_dir,
                session_id=sess["session_id"],
                utc_ts=now,
                event_type=f"REPAIR_PLAN_{new_status}",
                source_mode=sess["source_mode"],
                ble_profile=sess["ble_profile"],
                actor_id=actor_id,
                model_version="deterministic-hitl",
                dfa_from=sess["current_state"],
                dfa_to=sess["current_state"],
                verdict=new_status,
                transcript_text=transcript_text,
                extra={"plan_id": plan_id, "new_version": version + 1},
            )
        return {
            "status": new_status,
            "plan_id": plan_id,
            "version": version + 1,
            "decided_by": actor_id,
        }

    def override_visual_gate(
        self, *, session_id: str, supervisor_id: str, reason: str
    ) -> dict[str, Any]:
        """Allow supervisor override ONLY when gate_locked==1 and NO active hazard was recorded."""
        sess = self._get_session_or_raise(session_id)
        if sess["last_visual_verdict"] == "HAZARD_BLOCKED":
            raise ForbiddenError("Supervisor override is strictly forbidden on active visual hazards")
        if not int(sess["gate_locked"]):
            raise ForbiddenError("Visual gate is not locked; max unreadable retries have not been reached")

        transition_map = {
            "SHUTDOWN": "ISOLATED",
            "ISOLATED": "LOCKED_TAGGED",
            "STORED_ENERGY_CLEARED": "ZERO_ENERGY_VERIFIED",
        }
        target_state = transition_map.get(sess["current_state"])
        if not target_state:
            raise ConflictError(f"No visual gate active in state '{sess['current_state']}'")

        now = utc_now_iso()
        with begin_immediate(self.conn):
            if target_state == "ZERO_ENERGY_VERIFIED":
                ble_row = self.conn.execute(
                    "SELECT * FROM ble_readings WHERE session_id = ? AND consumed_at IS NULL ORDER BY utc_ts DESC LIMIT 1",
                    (session_id,),
                ).fetchone()
                if not ble_row:
                    raise ConflictError("Cannot override visual meter check without a valid unconsumed BLE reading")
                ok_ble, ble_reason = validate_ble_reading(
                    dict(ble_row),
                    expected_session_id=session_id,
                    expected_panel_id=sess["panel_id"],
                    hmac_secret=self.ble_hmac_secret,
                )
                if not ok_ble:
                    raise ForbiddenError(f"BLE hazard/fault prevents override: {ble_reason}")
                self.conn.execute(
                    "UPDATE ble_readings SET consumed_at = ? WHERE reading_id = ?",
                    (now, ble_row["reading_id"]),
                )

            self._advance_state(
                session_id=session_id,
                from_state=sess["current_state"],
                to_state=target_state,
                event_type="SUPERVISOR_VISUAL_OVERRIDE",
                actor_id=supervisor_id,
                model_version="supervisor-override",
                extra={"reason": reason},
            )
        return {"status": "ALLOWED", "new_state": target_state, "overridden_by": supervisor_id}

    def abort_session(
        self,
        *,
        session_id: str,
        actor_id: str,
        reason: str,
        transcript_text: str | None = None,
    ) -> dict[str, Any]:
        """Abort session cleanly; retains panel lock if personal padlock was already applied."""
        now = utc_now_iso()
        with begin_immediate(self.conn):
            sess = self._get_session_or_raise(session_id)
            cur = sess["current_state"]
            spec = self.policy.states[cur]
            if spec.terminal or cur in ("RESTORED", "LOCKED_ABORT_PENDING_RESTORE"):
                raise ConflictError(f"Cannot abort session from state '{cur}'")

            target = "LOCKED_ABORT_PENDING_RESTORE" if spec.locked_panel else "ABORTED_PRE_LOCK"
            self.conn.execute(
                "UPDATE repair_plans SET status = 'CANCELLED', decided_by = ?, version = version + 1 WHERE session_id = ? AND status = 'STAGED'",
                (f"abort:{actor_id}", session_id),
            )
            if target == "ABORTED_PRE_LOCK":
                self.conn.execute(
                    "UPDATE work_orders SET status = 'ABORTED', closed_at = ? WHERE session_id = ? AND status IN ('OPEN', 'WORK_AUTHORIZED')",
                    (now, session_id),
                )
            upd = self.conn.execute(
                """
                UPDATE loto_sessions
                SET current_state = ?, abort_reason = ?, retry_count = 0, gate_locked = 0,
                    version = version + 1, updated_at = ?
                WHERE session_id = ? AND current_state = ? AND version = ?
                """,
                (target, reason, now, session_id, cur, sess["version"]),
            )
            if upd.rowcount != 1:
                raise ConflictError("Concurrent abort conflict")
            append_audit_event(
                self.conn,
                self.priv_key,
                self.evidence_dir,
                session_id=session_id,
                utc_ts=now,
                event_type="SESSION_ABORTED",
                source_mode=sess["source_mode"],
                ble_profile=sess["ble_profile"],
                actor_id=actor_id,
                model_version="deterministic-kernel",
                dfa_from=cur,
                dfa_to=target,
                verdict=target,
                transcript_text=transcript_text,
                extra={"reason": reason, "panel_remains_locked": target == "LOCKED_ABORT_PENDING_RESTORE"},
            )
        return {
            "status": target,
            "new_state": target,
            "panel_remains_locked": target == "LOCKED_ABORT_PENDING_RESTORE",
            "reason": reason,
        }

    def close_session(
        self,
        *,
        session_id: str,
        actor_id: str,
        transcript_text: str | None = None,
    ) -> dict[str, Any]:
        """Close a RESTORED session cleanly and release the panel lock."""
        now = utc_now_iso()
        with begin_immediate(self.conn):
            sess = self._get_session_or_raise(session_id)
            if sess["current_state"] != "RESTORED":
                raise ConflictError(
                    f"Cannot close session from state '{sess['current_state']}'; must be RESTORED"
                )
            self.conn.execute(
                "UPDATE work_orders SET status = 'CLOSED', closed_at = ? WHERE session_id = ? AND status IN ('OPEN', 'WORK_AUTHORIZED')",
                (now, session_id),
            )
            self._advance_state(
                session_id=session_id,
                from_state="RESTORED",
                to_state="CLOSED",
                event_type="STATE_TO_CLOSED",
                actor_id=actor_id,
                model_version="deterministic-kernel",
                transcript_text=transcript_text,
            )
        return {"status": "ALLOWED", "new_state": "CLOSED"}
