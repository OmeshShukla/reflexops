"""FastAPI application exposing ReflexOps REST control plane and WS /ws/field/{session_id}."""

from __future__ import annotations

import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
from pydantic import BaseModel

from app.audit import export_evidence_bundle_zip, load_or_create_ed25519_keys
from app.config import REPO_ROOT, Settings, get_settings
from app.db import init_db, open_connection
from app.decision_client import DecisionClient, GeminiDecisionClient
from app.live_bridge import FrameRingBuffer, LiveSessionBridge
from app.policy import load_policy
from app.repair_planner import GeminiNeonRepairPlanner, RepairPlanner
from app.safety_kernel import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    SafetyKernel,
    ValidationBadRequestError,
)


class CreateSessionRequest(BaseModel):
    panel_id: str = "MCC-04"
    operator_id: str = "op_rohan"
    source_mode: str = "LIVE_WEBCAM"
    ble_profile: str = "VALID_3PHASE_LDL"
    worker_language: str = "auto"


class OverrideVisualGateRequest(BaseModel):
    supervisor_id: str = "sup_priya"
    reason: str


class DecideRepairPlanRequest(BaseModel):
    action: str
    version: int
    supervisor_id: str = "sup_priya"


class AbortSessionRequest(BaseModel):
    actor_id: str = "sup_priya"
    reason: str


class CloseSessionRequest(BaseModel):
    actor_id: str = "sup_priya"


def _render_simulated_frame(frame_id: str) -> bytes:
    """Return realistic simulated helmet JPEG when present, else neutral PIL fallback."""
    presets = {
        "breaker_closed": ("DISCONNECT DS-404", "POSITION: CLOSED / ON"),
        "breaker_open": ("DISCONNECT DS-404", "POSITION: OPEN / OFF"),
        "padlock_missing": ("LOTO HASP", "NO PADLOCK ATTACHED"),
        "padlock_on": ("LOTO HASP", "PERSONAL PADLOCK + DANGER TAG"),
        "meter_240v": ("TRUE RMS MULTIMETER", "240.0 V AC"),
        "meter_0v": ("TRUE RMS MULTIMETER", "0.00 V AC"),
        "occluded": ("", ""),
    }
    if frame_id not in presets:
        raise KeyError(f"Unknown simulated_frame_id '{frame_id}'")
    asset_path = REPO_ROOT / "assets" / "simulated_helmet" / f"{frame_id}.jpg"
    if asset_path.exists():
        return asset_path.read_bytes()
    header, body = presets[frame_id]
    occluded = frame_id == "occluded"
    img = Image.new("RGB", (480, 270), (10, 10, 12) if occluded else (52, 56, 62))
    if not occluded:
        draw = ImageDraw.Draw(img)
        draw.rectangle([32, 32, 448, 238], fill=(168, 176, 166), outline=(90, 94, 98), width=3)
        draw.text((56, 72), header, fill=(30, 34, 38))
        draw.text((56, 134), body, fill=(10, 12, 14))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def create_app(
    settings: Settings | None = None,
    *,
    decision_client: DecisionClient | None = None,
    repair_planner: RepairPlanner | None = None,
) -> FastAPI:
    """Create and configure a FastAPI app instance (dependency-injectable for testing)."""
    cfg = settings or get_settings()
    policy = load_policy(cfg.policy_path)
    conn = open_connection(cfg.db_path)
    init_db(conn)
    priv_key, pub_pem = load_or_create_ed25519_keys(cfg.key_dir)

    if decision_client is None:
        if not cfg.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY must be set when no mock DecisionClient is supplied")
        decision_client = GeminiDecisionClient(
            api_key=cfg.gemini_api_key,
            model=cfg.decision_model,
            timeout_s=cfg.decision_timeout_s,
        )

    if repair_planner is None:
        repair_planner = GeminiNeonRepairPlanner(
            api_key=cfg.gemini_api_key,
            model=cfg.neon_model,
            use_vertex=cfg.use_vertex_for_neon,
            gcp_project=cfg.google_cloud_project,
        )

    kernel = SafetyKernel(
        conn=conn,
        policy=policy,
        decision_client=decision_client,
        repair_planner=repair_planner,
        priv_key=priv_key,
        evidence_dir=cfg.evidence_dir,
        ble_hmac_secret=cfg.ble_hmac_secret,
    )

    active_bridges: dict[str, LiveSessionBridge] = {}
    frame_buffers: dict[str, FrameRingBuffer] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        for bridge in list(active_bridges.values()):
            await bridge.close()
        conn.close()

    app = FastAPI(title="ReflexOps LOTO Engine", version="0.3.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.kernel = kernel
    app.state.settings = cfg
    app.state.pub_pem = pub_pem
    app.state.active_bridges = active_bridges
    app.state.frame_buffers = frame_buffers

    def _map_err(exc: Exception) -> HTTPException:
        if isinstance(exc, NotFoundError):
            return HTTPException(status_code=404, detail=str(exc))
        if isinstance(exc, ConflictError):
            return HTTPException(status_code=409, detail=str(exc))
        if isinstance(exc, ForbiddenError):
            return HTTPException(status_code=403, detail=str(exc))
        if isinstance(exc, ValidationBadRequestError):
            return HTTPException(status_code=400, detail=str(exc))
        return HTTPException(status_code=500, detail=str(exc))

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "policy_id": policy.policy_id,
            "states": len(policy.states),
        }

    @app.get("/api/sessions")
    def list_sessions() -> dict[str, Any]:
        rows = conn.execute(
            "SELECT * FROM loto_sessions ORDER BY created_at DESC LIMIT 20"
        ).fetchall()
        return {"sessions": [dict(r) for r in rows]}

    @app.get("/api/simulated-frames/{frame_id}")
    def get_simulated_frame(frame_id: str) -> Response:
        try:
            jpeg = _render_simulated_frame(frame_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(content=jpeg, media_type="image/jpeg")

    @app.get("/api/sessions/{session_id}/blobs/{filename}")
    def get_session_blob(session_id: str, filename: str) -> Response:
        if not filename or Path(filename).name != filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid blob filename")
        sess_dir = (cfg.evidence_dir / session_id).resolve()
        target = (sess_dir / filename).resolve()
        if target.parent != sess_dir or not target.is_file():
            raise HTTPException(status_code=404, detail="Blob not found")
        media = "image/jpeg" if filename.endswith(".jpg") else (
            "application/json" if filename.endswith(".json") else "text/plain"
        )
        return Response(content=target.read_bytes(), media_type=media)

    @app.post("/api/sessions")
    def create_session(req: CreateSessionRequest) -> dict[str, Any]:
        try:
            return kernel.create_session(
                panel_id=req.panel_id,
                operator_id=req.operator_id,
                source_mode=req.source_mode,
                ble_profile=req.ble_profile,
                worker_language=req.worker_language,
            )
        except Exception as exc:
            raise _map_err(exc) from exc

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        try:
            return kernel.get_session_snapshot(session_id)
        except Exception as exc:
            raise _map_err(exc) from exc

    @app.post("/api/sessions/{session_id}/ble-reading")
    def record_ble_reading(session_id: str) -> dict[str, Any]:
        try:
            return kernel.record_ble_reading(session_id)
        except Exception as exc:
            raise _map_err(exc) from exc

    @app.post("/api/sessions/{session_id}/override-visual-gate")
    async def override_visual_gate(session_id: str, req: OverrideVisualGateRequest) -> dict[str, Any]:
        try:
            res = kernel.override_visual_gate(
                session_id=session_id,
                supervisor_id=req.supervisor_id,
                reason=req.reason,
            )
        except Exception as exc:
            raise _map_err(exc) from exc
        bridge = active_bridges.get(session_id)
        if bridge:
            await bridge.sync_external_state_change(
                f"Supervisor {req.supervisor_id} overrode unreadable visual gate; state is now {res['new_state']}."
            )
        return res

    @app.post("/api/repair-plans/{plan_id}/decide")
    async def decide_repair_plan(plan_id: str, req: DecideRepairPlanRequest) -> dict[str, Any]:
        try:
            res = kernel.decide_repair_plan(
                plan_id=plan_id,
                action=req.action,
                version=req.version,
                actor_id=f"ui:{req.supervisor_id}",
            )
        except Exception as exc:
            raise _map_err(exc) from exc
        plan_row = conn.execute(
            "SELECT session_id FROM repair_plans WHERE plan_id = ?", (plan_id,)
        ).fetchone()
        if plan_row and str(plan_row["session_id"]) in active_bridges:
            await active_bridges[str(plan_row["session_id"])].sync_external_state_change(
                f"Supervisor {req.supervisor_id} set repair plan {plan_id} to {res['status']}."
            )
        return res

    @app.post("/api/sessions/{session_id}/abort")
    async def abort_session(session_id: str, req: AbortSessionRequest) -> dict[str, Any]:
        try:
            res = kernel.abort_session(
                session_id=session_id,
                actor_id=f"ui:{req.actor_id}",
                reason=req.reason,
            )
        except Exception as exc:
            raise _map_err(exc) from exc
        bridge = active_bridges.get(session_id)
        if bridge:
            await bridge.sync_external_state_change(
                f"Session aborted by {req.actor_id}; state is now {res['new_state']}."
            )
        return res

    @app.post("/api/sessions/{session_id}/close")
    async def close_session(session_id: str, req: CloseSessionRequest) -> dict[str, Any]:
        try:
            res = kernel.close_session(
                session_id=session_id,
                actor_id=f"ui:{req.actor_id}",
            )
        except Exception as exc:
            raise _map_err(exc) from exc
        bridge = active_bridges.get(session_id)
        if bridge:
            await bridge.sync_external_state_change(
                f"Work order closed by {req.actor_id}; state is now CLOSED."
            )
        return res

    @app.get("/api/sessions/{session_id}/evidence-bundle")
    def download_evidence_bundle(session_id: str) -> Response:
        try:
            zip_bytes = export_evidence_bundle_zip(conn, session_id, cfg.evidence_dir, pub_pem)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": f"attachment; filename=reflexops_{session_id}_evidence.zip"},
        )

    @app.get("/api/benchmarks/latest")
    def get_latest_benchmarks() -> dict[str, Any]:
        summary_file = cfg.benchmark_dir / "summary.json"
        if not summary_file.exists():
            return {"status": "no_benchmarks_run_yet", "tier1": None, "tier2": None}
        return json.loads(summary_file.read_text(encoding="utf-8"))

    @app.websocket("/ws/field/{session_id}")
    async def ws_field(websocket: WebSocket, session_id: str) -> None:
        try:
            snap = kernel.get_session_snapshot(session_id)
        except NotFoundError:
            await websocket.close(code=4404, reason="Session not found")
            return

        await websocket.accept()
        sess = snap["session"]
        fb = frame_buffers.setdefault(
            session_id, FrameRingBuffer(ttl_s=5.0, max_age_s=cfg.frame_max_age_s)
        )

        async def send_audio(pcm_24k: bytes) -> None:
            await websocket.send_bytes(b"\x03" + pcm_24k)

        async def send_ctrl(payload: dict[str, Any]) -> None:
            await websocket.send_text(json.dumps(payload))

        bridge: LiveSessionBridge | None = None
        if cfg.gemini_api_key:
            bridge = LiveSessionBridge(
                session_id=session_id,
                api_key=cfg.gemini_api_key,
                live_model=cfg.live_model,
                kernel=kernel,
                frame_buffer=fb,
                send_binary_audio=send_audio,
                send_control_json=send_ctrl,
                idle_close_s=cfg.live_idle_close_s,
                watchdog_debounce_ms=cfg.watchdog_debounce_ms,
            )
            active_bridges[session_id] = bridge
            await bridge.start()

        try:
            while True:
                msg = await websocket.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    raw = msg["bytes"]
                    if not raw:
                        continue
                    tag, body = raw[0], raw[1:]
                    if tag == 0x01 and bridge is not None:
                        await bridge.push_audio_pcm16k(body)
                    elif tag == 0x02:
                        fb.push(body)
                elif msg.get("text") is not None:
                    ctrl = json.loads(msg["text"])
                    ctype = ctrl.get("type")
                    if ctype == "simulated_frame_id":
                        if sess["source_mode"] != "SIMULATED_HELMET":
                            await send_ctrl(
                                {
                                    "type": "error",
                                    "code": 403,
                                    "reason": "Simulated frames rejected: session source_mode is LIVE_WEBCAM",
                                }
                            )
                            continue
                        try:
                            jpeg = _render_simulated_frame(str(ctrl.get("frame_id", "")))
                            fb.push(jpeg)
                            await send_ctrl({"type": "simulated_frame_ack", "frame_id": ctrl.get("frame_id")})
                        except KeyError as exc:
                            await send_ctrl({"type": "error", "code": 400, "reason": str(exc)})
                    elif ctype == "mic_idle_pause" and bridge is not None:
                        await bridge.close()
                    elif ctype == "mic_resume" and bridge is not None and bridge._live_session is None:
                        await bridge.start()
        except WebSocketDisconnect:
            pass
        finally:
            if bridge is not None:
                await bridge.close()
                active_bridges.pop(session_id, None)

    dist_dir = REPO_ROOT / "frontend" / "dist"
    if dist_dir.is_dir():
        dist_root = dist_dir.resolve()
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> Response:
            if full_path.startswith("api/") or full_path == "api" or full_path.startswith("ws/"):
                raise HTTPException(status_code=404, detail="Not found")
            if full_path:
                candidate = (dist_dir / full_path).resolve()
                if candidate.is_relative_to(dist_root) and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(dist_dir / "index.html")

    return app


def get_default_app() -> FastAPI:
    """Lazy ASGI app factory for uvicorn (`uvicorn app.main:get_default_app --factory`)."""
    return create_app()
