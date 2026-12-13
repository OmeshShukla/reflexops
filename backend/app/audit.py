"""Ed25519 hash-chained audit ledger, blob archiver, and offline-verifiable bundle export."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sqlite3
import zipfile
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize `obj` deterministically following RFC 8785 key sorting and compact separators."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def load_or_create_ed25519_keys(key_dir: Path) -> tuple[Ed25519PrivateKey, bytes]:
    """Load persisted Ed25519 signing keypair or generate a new one on first boot."""
    key_dir.mkdir(parents=True, exist_ok=True)
    priv_path = key_dir / "ed25519_private.pem"
    pub_path = key_dir / "ed25519_public.pem"
    if priv_path.exists() and pub_path.exists():
        priv = serialization.load_pem_private_key(priv_path.read_bytes(), password=None)
        if not isinstance(priv, Ed25519PrivateKey):
            raise TypeError("Expected Ed25519 private key")
        return priv, pub_path.read_bytes()

    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    priv_path.write_bytes(priv_pem)
    pub_path.write_bytes(pub_pem)
    return priv, pub_pem


def genesis_hash(session_id: str, source_mode: str) -> str:
    """Compute deterministic genesis hash for sequence 1 of a session."""
    return sha256_hex(f"GENESIS:{session_id}:{source_mode}".encode("utf-8"))


def append_audit_event(
    conn: sqlite3.Connection,
    priv_key: Ed25519PrivateKey,
    evidence_dir: Path,
    *,
    session_id: str,
    utc_ts: str,
    event_type: str,
    source_mode: str,
    ble_profile: str,
    actor_id: str,
    model_version: str,
    dfa_from: str,
    dfa_to: str,
    verdict: str,
    decision_probs: dict[str, Any] | None = None,
    ble_payload_bytes: bytes | None = None,
    transcript_text: str | None = None,
    frame_jpeg_bytes: bytes | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append an Ed25519-signed audit event inside an active BEGIN IMMEDIATE transaction."""
    last = conn.execute(
        "SELECT seq_id, entry_hash FROM audit_events WHERE session_id = ? ORDER BY seq_id DESC LIMIT 1",
        (session_id,),
    ).fetchone()
    if last is None:
        seq_id = 1
        prev_hash = genesis_hash(session_id, source_mode)
    else:
        seq_id = int(last["seq_id"]) + 1
        prev_hash = str(last["entry_hash"])

    sess_blob_dir = evidence_dir / session_id
    sess_blob_dir.mkdir(parents=True, exist_ok=True)
    blob_paths: dict[str, str] = {}

    frame_sha256: str | None = None
    if frame_jpeg_bytes is not None:
        fname = f"seq_{seq_id:04d}.jpg"
        (sess_blob_dir / fname).write_bytes(frame_jpeg_bytes)
        blob_paths["frame"] = f"evidence_blobs/{session_id}/{fname}"
        frame_sha256 = sha256_hex(frame_jpeg_bytes)

    transcript_sha256: str | None = None
    if transcript_text is not None:
        t_bytes = transcript_text.encode("utf-8")
        fname = f"seq_{seq_id:04d}_transcript.txt"
        (sess_blob_dir / fname).write_bytes(t_bytes)
        blob_paths["transcript"] = f"evidence_blobs/{session_id}/{fname}"
        transcript_sha256 = sha256_hex(t_bytes)

    ble_sha256: str | None = None
    if ble_payload_bytes is not None:
        fname = f"seq_{seq_id:04d}_ble.json"
        (sess_blob_dir / fname).write_bytes(ble_payload_bytes)
        blob_paths["ble"] = f"evidence_blobs/{session_id}/{fname}"
        ble_sha256 = sha256_hex(ble_payload_bytes)

    payload = {
        "seq_id": seq_id,
        "session_id": session_id,
        "utc_ts": utc_ts,
        "event_type": event_type,
        "source_mode": source_mode,
        "ble_profile": ble_profile,
        "actor_id": actor_id,
        "model_version": model_version,
        "dfa_from": dfa_from,
        "dfa_to": dfa_to,
        "verdict": verdict,
        "decision_probs": decision_probs or {},
        "ble_payload_sha256": ble_sha256,
        "transcript_sha256": transcript_sha256,
        "frame_sha256": frame_sha256,
        "blob_paths": blob_paths,
        "extra": extra or {},
        "prev_hash": prev_hash,
    }
    canon_bytes = canonical_json_bytes(payload)
    sig_b64 = base64.b64encode(priv_key.sign(canon_bytes)).decode("ascii")
    entry_hash = sha256_hex(canon_bytes + sig_b64.encode("ascii"))

    conn.execute(
        """
        INSERT INTO audit_events (
            session_id, seq_id, utc_ts, event_type, source_mode, actor_id,
            dfa_from, dfa_to, verdict, canonical_json, prev_hash, event_sig, entry_hash, blob_paths_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session_id,
            seq_id,
            utc_ts,
            event_type,
            source_mode,
            actor_id,
            dfa_from,
            dfa_to,
            verdict,
            canon_bytes.decode("utf-8"),
            prev_hash,
            sig_b64,
            entry_hash,
            json.dumps(blob_paths, sort_keys=True),
        ),
    )
    return {
        "seq_id": seq_id,
        "utc_ts": utc_ts,
        "event_type": event_type,
        "dfa_from": dfa_from,
        "dfa_to": dfa_to,
        "verdict": verdict,
        "entry_hash": entry_hash,
        "prev_hash": prev_hash,
        "blob_paths": blob_paths,
        "payload": payload,
    }


def verify_session_chain(conn: sqlite3.Connection, session_id: str, public_key_pem: bytes) -> tuple[bool, str]:
    """Verify hash chaining and Ed25519 signatures for all events of a session."""
    pub = serialization.load_pem_public_key(public_key_pem)
    if not isinstance(pub, Ed25519PublicKey):
        return False, "Invalid Ed25519 public key"
    sess = conn.execute(
        "SELECT source_mode FROM loto_sessions WHERE session_id = ?", (session_id,)
    ).fetchone()
    if not sess:
        return False, "Session not found"
    rows = conn.execute(
        "SELECT * FROM audit_events WHERE session_id = ? ORDER BY seq_id ASC",
        (session_id,),
    ).fetchall()
    expected_prev = genesis_hash(session_id, str(sess["source_mode"]))
    for idx, row in enumerate(rows, start=1):
        if int(row["seq_id"]) != idx:
            return False, f"Non-contiguous seq_id at {row['seq_id']}"
        if str(row["prev_hash"]) != expected_prev:
            return False, f"prev_hash mismatch at seq_id={idx}"
        canon_bytes = str(row["canonical_json"]).encode("utf-8")
        try:
            pub.verify(base64.b64decode(str(row["event_sig"])), canon_bytes)
        except Exception as exc:
            return False, f"Ed25519 signature invalid at seq_id={idx}: {exc}"
        expected_entry = sha256_hex(canon_bytes + str(row["event_sig"]).encode("ascii"))
        if str(row["entry_hash"]) != expected_entry:
            return False, f"entry_hash mismatch at seq_id={idx}"
        expected_prev = expected_entry
    return True, f"Verified {len(rows)} audit events"


_STANDALONE_VERIFY_SCRIPT = '''"""Offline Ed25519 + SHA-256 evidence bundle verifier."""
import base64
import hashlib
import json
import sys
from pathlib import Path
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


def verify_bundle(bundle_dir: Path) -> None:
    pub = serialization.load_pem_public_key((bundle_dir / "public_key.pem").read_bytes())
    assert isinstance(pub, Ed25519PublicKey)
    data = json.loads((bundle_dir / "audit_chain.json").read_text(encoding="utf-8"))
    session_id = data["session_id"]
    source_mode = data["source_mode"]
    expected_prev = hashlib.sha256(f"GENESIS:{session_id}:{source_mode}".encode("utf-8")).hexdigest()

    events = data["events"]
    for idx, ev in enumerate(events, start=1):
        assert ev["seq_id"] == idx, f"seq_id gap at {ev['seq_id']}"
        assert ev["prev_hash"] == expected_prev, f"prev_hash mismatch at seq {idx}"
        canon_bytes = ev["canonical_json"].encode("utf-8")
        pub.verify(base64.b64decode(ev["event_sig"]), canon_bytes)
        expected_entry = hashlib.sha256(canon_bytes + ev["event_sig"].encode("ascii")).hexdigest()
        assert ev["entry_hash"] == expected_entry, f"entry_hash mismatch at seq {idx}"
        payload = json.loads(ev["canonical_json"])
        assert payload["seq_id"] == ev["seq_id"]
        assert payload["utc_ts"] == ev["utc_ts"]
        assert payload["event_type"] == ev["event_type"]
        assert payload["session_id"] == session_id
        assert payload["source_mode"] == source_mode
        assert payload["prev_hash"] == expected_prev
        for kind, rel in payload.get("blob_paths", {}).items():
            blob_bytes = (bundle_dir / rel).read_bytes()
            digest = hashlib.sha256(blob_bytes).hexdigest()
            key = {"frame": "frame_sha256", "transcript": "transcript_sha256", "ble": "ble_payload_sha256"}[kind]
            assert payload[key] == digest, f"blob sha256 mismatch for {rel}"
        expected_prev = expected_entry
    assert events, "No audit events present"
    last_payload = json.loads(events[-1]["canonical_json"])
    assert data["current_state"] == last_payload["dfa_to"], "current_state wrapper mismatch"
    assert data["ble_profile"] == last_payload["ble_profile"], "ble_profile wrapper mismatch"
    print(f"OK: Verified {len(events)} events and all archived blobs for session {session_id}")


if __name__ == "__main__":
    verify_bundle(Path(__file__).resolve().parent)
'''


def export_evidence_bundle_zip(
    conn: sqlite3.Connection,
    session_id: str,
    evidence_dir: Path,
    public_key_pem: bytes,
) -> bytes:
    """Export an offline-verifiable ZIP bundle containing canonical chain, public key, blobs, and verifier."""
    ok, msg = verify_session_chain(conn, session_id, public_key_pem)
    if not ok:
        raise ValueError(f"Audit chain verification failed prior to export: {msg}")

    sess = conn.execute("SELECT * FROM loto_sessions WHERE session_id = ?", (session_id,)).fetchone()
    rows = conn.execute(
        "SELECT * FROM audit_events WHERE session_id = ? ORDER BY seq_id ASC", (session_id,)
    ).fetchall()

    chain_doc = {
        "session_id": session_id,
        "panel_id": str(sess["panel_id"]),
        "source_mode": str(sess["source_mode"]),
        "ble_profile": str(sess["ble_profile"]),
        "current_state": str(sess["current_state"]),
        "disclaimer": "ALCOA-inspired Ed25519-signed evidence prototype (non-certified).",
        "events": [
            {
                "seq_id": int(r["seq_id"]),
                "utc_ts": str(r["utc_ts"]),
                "event_type": str(r["event_type"]),
                "canonical_json": str(r["canonical_json"]),
                "prev_hash": str(r["prev_hash"]),
                "event_sig": str(r["event_sig"]),
                "entry_hash": str(r["entry_hash"]),
            }
            for r in rows
        ],
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("audit_chain.json", json.dumps(chain_doc, indent=2, sort_keys=True))
        zf.writestr("public_key.pem", public_key_pem)
        zf.writestr("verify_bundle.py", _STANDALONE_VERIFY_SCRIPT)
        for r in rows:
            blobs = json.loads(str(r["blob_paths_json"]))
            for rel in blobs.values():
                blob_file = evidence_dir / session_id / Path(rel).name
                if blob_file.exists():
                    zf.write(blob_file, arcname=rel)
    return buf.getvalue()
