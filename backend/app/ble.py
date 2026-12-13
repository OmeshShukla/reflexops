"""Startup-locked 6-point 3-phase 415V simulated BLE multimeter with anti-replay HMAC."""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from typing import Any

from app.audit import canonical_json_bytes
from app.db import utc_now_iso

DEAD_KEYS = ("L1_L2", "L2_L3", "L3_L1", "L1_G", "L2_G", "L3_G")
AC_DISCLAIMER = (
    "AC voltage verification only; does not verify stored DC bus capacitance or non-electrical energy."
)


def _sign_ble_payload(secret: str, payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "hmac_sig"}
    return hmac.new(secret.encode("utf-8"), canonical_json_bytes(body), hashlib.sha256).hexdigest()


def generate_ble_reading(
    *,
    session_id: str,
    panel_id: str,
    ble_profile: str,
    hmac_secret: str,
) -> dict[str, Any]:
    """Generate a hardware-simulated signed BLE Live-Dead-Live reading for `ble_profile`."""
    reading_id = f"BLE-{uuid.uuid4().hex[:8].upper()}"
    nonce = uuid.uuid4().hex
    utc_ts = utc_now_iso()

    if ble_profile == "VALID_3PHASE_LDL":
        mode = "AC"
        battery_ok = True
        live_before_v = 240.1
        dead_6pt_v = {k: 0.0 for k in DEAD_KEYS}
        live_after_v = 240.0
    elif ble_profile == "LIVE_240V_HAZARD":
        mode = "AC"
        battery_ok = True
        live_before_v = 240.2
        dead_6pt_v = {"L1_L2": 240.0, "L2_L3": 0.0, "L3_L1": 240.0, "L1_G": 239.8, "L2_G": 0.0, "L3_G": 0.0}
        live_after_v = 240.1
    elif ble_profile == "OPEN_LEAD_FAULT":
        mode = "AC"
        battery_ok = True
        live_before_v = 0.0
        dead_6pt_v = {k: 0.0 for k in DEAD_KEYS}
        live_after_v = 0.0
    elif ble_profile == "LOW_BATTERY_DC":
        mode = "DC"
        battery_ok = False
        live_before_v = 240.0
        dead_6pt_v = {k: 0.0 for k in DEAD_KEYS}
        live_after_v = 240.0
    else:
        raise ValueError(f"Unsupported ble_profile: {ble_profile}")

    payload: dict[str, Any] = {
        "reading_id": reading_id,
        "session_id": session_id,
        "panel_id": panel_id,
        "utc_ts": utc_ts,
        "nonce": nonce,
        "mode": mode,
        "battery_ok": battery_ok,
        "live_before_v": live_before_v,
        "dead_6pt_v": dead_6pt_v,
        "live_after_v": live_after_v,
        "disclaimer": AC_DISCLAIMER,
    }
    payload["hmac_sig"] = _sign_ble_payload(hmac_secret, payload)
    return payload


def validate_ble_reading(
    row: dict[str, Any],
    *,
    expected_session_id: str,
    expected_panel_id: str,
    hmac_secret: str,
) -> tuple[bool, str]:
    """Deterministically validate HMAC binding, non-replay, battery, AC mode, and Live-Dead-Live."""
    if row.get("consumed_at") is not None:
        return False, "BLE reading already consumed (replay rejected)"
    if row.get("session_id") != expected_session_id or row.get("panel_id") != expected_panel_id:
        return False, "BLE reading bound to different session or panel"

    dead_6pt = (
        json.loads(row["dead_6pt_json"])
        if isinstance(row.get("dead_6pt_json"), str)
        else row.get("dead_6pt_v", {})
    )
    unsigned_payload = {
        "reading_id": row["reading_id"],
        "session_id": row["session_id"],
        "panel_id": row["panel_id"],
        "utc_ts": row["utc_ts"],
        "nonce": row["nonce"],
        "mode": row["mode"],
        "battery_ok": bool(row["battery_ok"]),
        "live_before_v": float(row["live_before_v"]),
        "dead_6pt_v": dead_6pt,
        "live_after_v": float(row["live_after_v"]),
        "disclaimer": AC_DISCLAIMER,
    }
    expected_sig = _sign_ble_payload(hmac_secret, unsigned_payload)
    if not hmac.compare_digest(expected_sig, str(row["hmac_sig"])):
        return False, "BLE HMAC signature verification failed"

    if not bool(row["battery_ok"]):
        return False, "BLE meter battery low (battery_ok=False)"
    if str(row["mode"]).upper() != "AC":
        return False, f"BLE meter set to {row['mode']} instead of AC mode"

    live_before = float(row["live_before_v"])
    live_after = float(row["live_after_v"])
    if live_before < 200.0 or live_after < 200.0:
        return (
            False,
            f"Live-Dead-Live failed (open-lead/faulty meter: live_before={live_before}V, live_after={live_after}V)",
        )

    for pair in DEAD_KEYS:
        if pair not in dead_6pt:
            return False, f"Missing 3-phase measurement pair {pair}"
        val = float(dead_6pt[pair])
        if val >= 2.0:
            return False, f"Residual live voltage detected on {pair}: {val}V AC"

    return True, "6-point 3-phase Live-Dead-Live AC verification passed"
