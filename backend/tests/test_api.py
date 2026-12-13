"""FastAPI REST & WebSocket integration tests for ReflexOps backend."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.audit import load_or_create_ed25519_keys
from app.config import Settings
from app.db import init_db, open_connection
from app.live_bridge import FrameRingBuffer, LiveSessionBridge
from app.main import create_app
from app.policy import load_policy
from app.safety_kernel import SafetyKernel
from tests.test_safety_kernel import StubDecisionClient, StubRepairPlanner


def _make_client(tmp_path: Path) -> TestClient:
    repo_root = Path(__file__).resolve().parents[2]
    settings = Settings(
        policy_path=repo_root / "policies" / "loto.yaml",
        db_path=tmp_path / "data" / "reflexops.db",
        evidence_dir=tmp_path / "data" / "evidence_blobs",
        key_dir=tmp_path / "data" / "keys",
        benchmark_dir=tmp_path / "eval" / "results",
        gemini_api_key=None,
    )
    app = create_app(
        settings,
        decision_client=StubDecisionClient(),
        repair_planner=StubRepairPlanner(),
    )
    return TestClient(app)


def test_rest_session_lifecycle_conflicts_and_ws_source_lock(tmp_path: Path):
    with _make_client(tmp_path) as client:
        assert client.get("/api/health").json()["states"] == 12

        # Create LIVE_WEBCAM session
        r1 = client.post(
            "/api/sessions",
            json={"panel_id": "MCC-04", "operator_id": "op_rohan", "source_mode": "LIVE_WEBCAM"},
        )
        assert r1.status_code == 200
        sid = r1.json()["session"]["session_id"]

        # GET /api/sessions returns created session
        r_list = client.get("/api/sessions")
        assert r_list.status_code == 200
        assert any(s["session_id"] == sid for s in r_list.json()["sessions"])

        # GET /api/simulated-frames/{frame_id} serves JPEG & 404s on unknown ID
        r_img = client.get("/api/simulated-frames/meter_0v")
        assert r_img.status_code == 200
        assert r_img.headers["content-type"] == "image/jpeg"
        assert client.get("/api/simulated-frames/does_not_exist").status_code == 404

        # Path traversal rejection on /blobs/
        assert client.get(f"/api/sessions/{sid}/blobs/..secret.txt").status_code == 400
        assert client.get(f"/api/sessions/{sid}/blobs/..%2Fsecret.txt").status_code in (400, 404)
        assert client.get(f"/api/sessions/{sid}/blobs/missing.jpg").status_code == 404

        # Partial unique index blocks second active session on MCC-04
        r_dup = client.post(
            "/api/sessions",
            json={"panel_id": "MCC-04", "operator_id": "op_other", "source_mode": "LIVE_WEBCAM"},
        )
        assert r_dup.status_code == 409

        # WebSocket rejects simulated_frame_id on LIVE_WEBCAM session (fixes FR-2 spoofing backdoor)
        with client.websocket_connect(f"/ws/field/{sid}") as ws:
            ws.send_json({"type": "simulated_frame_id", "frame_id": "meter_0v"})
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == 403

        # Pre-lock abort transitions to ABORTED_PRE_LOCK and second abort returns 409
        r_ab = client.post(
            f"/api/sessions/{sid}/abort",
            json={"actor_id": "sup_priya", "reason": "Wrong bay"},
        )
        assert r_ab.status_code == 200
        assert r_ab.json()["new_state"] == "ABORTED_PRE_LOCK"

        r_ab2 = client.post(
            f"/api/sessions/{sid}/abort",
            json={"actor_id": "sup_priya", "reason": "Repeat"},
        )
        assert r_ab2.status_code == 409

        # Evidence bundle endpoint returns valid ZIP
        r_zip = client.get(f"/api/sessions/{sid}/evidence-bundle")
        assert r_zip.status_code == 200
        assert r_zip.headers["content-type"] == "application/zip"

        # Now SIMULATED_HELMET session can be created and accepts simulated_frame_id
        r2 = client.post(
            "/api/sessions",
            json={"panel_id": "MCC-04", "operator_id": "op_rohan", "source_mode": "SIMULATED_HELMET"},
        )
        assert r2.status_code == 200
        sid2 = r2.json()["session"]["session_id"]
        with client.websocket_connect(f"/ws/field/{sid2}") as ws:
            ws.send_json({"type": "simulated_frame_id", "frame_id": "meter_0v"})
            ack = ws.receive_json()
            assert ack["type"] == "simulated_frame_ack"


def test_frame_ring_buffer_speech_alignment_and_staleness():
    fb = FrameRingBuffer(ttl_s=5.0, max_age_s=3.0)
    fb.push(b"frame_t10", ts=10.0)
    fb.push(b"frame_t11", ts=11.0)
    fb.push(b"frame_t12", ts=12.0)

    # Matches frame closest to speech_start_ts=10.9 (within ±1.0s)
    match = fb.lookup_for_turn(speech_start_ts=10.9, now=12.2)
    assert match.jpeg_bytes == b"frame_t11"

    # Returns None if all frames are > max_age_s (3.0s) old -> triggers NO_RECENT_FRAME
    stale = fb.lookup_for_turn(speech_start_ts=11.0, now=15.5)
    assert stale.jpeg_bytes is None


@pytest.mark.asyncio
async def test_live_bridge_receive_loop_handles_multiple_turns(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    conn = open_connection(tmp_path / "db.sqlite")
    init_db(conn)
    priv_key, _ = load_or_create_ed25519_keys(tmp_path / "keys")
    policy = load_policy(repo_root / "policies" / "loto.yaml")
    kernel = SafetyKernel(
        conn=conn,
        policy=policy,
        decision_client=StubDecisionClient(),
        repair_planner=StubRepairPlanner(),
        priv_key=priv_key,
        evidence_dir=tmp_path / "blobs",
        ble_hmac_secret="test-secret",
    )
    sid = kernel.create_session(panel_id="MCC-04", operator_id="op_rohan", source_mode="SIMULATED_HELMET")["session"]["session_id"]

    turn1 = [
        SimpleNamespace(
            server_content=SimpleNamespace(
                input_transcription=SimpleNamespace(text="Turn one."),
                output_transcription=SimpleNamespace(text="Reply one."),
                model_turn=None,
                interrupted=False,
                interaction_status=None,
                turn_complete=True,
            ),
            tool_call=None,
            tool_call_cancellation=None,
            session_resumption_update=None,
        )
    ]
    turn2 = [
        SimpleNamespace(
            server_content=SimpleNamespace(
                input_transcription=SimpleNamespace(text="Turn two."),
                output_transcription=SimpleNamespace(text="Reply two."),
                model_turn=None,
                interrupted=False,
                interaction_status=None,
                turn_complete=True,
            ),
            tool_call=None,
            tool_call_cancellation=None,
            session_resumption_update=None,
        )
    ]

    class StubLiveSession:
        def __init__(self):
            self._turns = [turn1, turn2, []]

        async def receive(self):
            items = self._turns.pop(0) if self._turns else []
            for item in items:
                yield item

    sent_ctrl = []

    async def send_audio(_: bytes) -> None:
        pass

    async def send_ctrl(msg: dict) -> None:
        sent_ctrl.append(msg)

    bridge = LiveSessionBridge(
        session_id=sid,
        api_key="dummy",
        live_model="gemini-4-live",
        kernel=kernel,
        frame_buffer=FrameRingBuffer(),
        send_binary_audio=send_audio,
        send_control_json=send_ctrl,
        watchdog_debounce_ms=10,
    )
    bridge._live_session = StubLiveSession()
    await bridge._receive_loop()
    conn.close()

    texts = [m["text"] for m in sent_ctrl if m.get("type") == "transcript_delta"]
    assert "Turn one." in texts
    assert "Turn two." in texts
    assert "Reply two." in texts


@pytest.mark.asyncio
async def test_live_bridge_clears_expired_resumption_handle_and_reconnects(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    conn = open_connection(tmp_path / "db.sqlite")
    init_db(conn)
    priv_key, _ = load_or_create_ed25519_keys(tmp_path / "keys")
    policy = load_policy(repo_root / "policies" / "loto.yaml")
    kernel = SafetyKernel(
        conn=conn,
        policy=policy,
        decision_client=StubDecisionClient(),
        repair_planner=StubRepairPlanner(),
        priv_key=priv_key,
        evidence_dir=tmp_path / "blobs",
        ble_hmac_secret="test-secret",
    )
    sid = kernel.create_session(panel_id="MCC-04", operator_id="op_rohan", source_mode="SIMULATED_HELMET")["session"]["session_id"]
    conn.execute("UPDATE loto_sessions SET resumption_handle = 'stale-handle-123' WHERE session_id = ?", (sid,))

    seen_handles = []
    sent_ctrl = []

    class FakeCtxMgr:
        def __init__(self, handle):
            self.handle = handle

        async def __aenter__(self):
            if self.handle == "stale-handle-123":
                raise RuntimeError("1008 BidiGenerateContent session not found or expired")
            return SimpleNamespace(receive=lambda: _empty_async_gen())

        async def __aexit__(self, *_):
            return False

    async def _empty_async_gen():
        if False:
            yield None

    async def send_audio(_: bytes) -> None:
        pass

    async def send_ctrl(msg: dict) -> None:
        sent_ctrl.append(msg)

    bridge = LiveSessionBridge(
        session_id=sid,
        api_key="dummy",
        live_model="gemini-4-live",
        kernel=kernel,
        frame_buffer=FrameRingBuffer(),
        send_binary_audio=send_audio,
        send_control_json=send_ctrl,
    )

    def fake_connect(*, model, config):
        h = config.session_resumption.handle
        seen_handles.append(h)
        return FakeCtxMgr(h)

    bridge.client = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=fake_connect)))
    await bridge.start()
    await bridge.close()

    row = conn.execute("SELECT resumption_handle FROM loto_sessions WHERE session_id = ?", (sid,)).fetchone()
    conn.close()
    assert seen_handles == ["stale-handle-123", None]
    assert row["resumption_handle"] is None
    assert any(m.get("type") == "session_rehydrated" for m in sent_ctrl)


def test_close_session_endpoint_requires_restored_and_unlocks_new_session(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    settings = Settings(
        policy_path=repo_root / "policies" / "loto.yaml",
        db_path=tmp_path / "data" / "reflexops.db",
        evidence_dir=tmp_path / "data" / "evidence_blobs",
        key_dir=tmp_path / "data" / "keys",
        gemini_api_key=None,
    )
    app = create_app(settings, decision_client=StubDecisionClient(), repair_planner=StubRepairPlanner())
    with TestClient(app) as client:
        r = client.post(
            "/api/sessions",
            json={"panel_id": "MCC-04", "operator_id": "op_rohan", "source_mode": "SIMULATED_HELMET"},
        )
        assert r.status_code == 200
        sid = r.json()["session"]["session_id"]

        # Closing from IDLE must return 409 Conflict
        assert client.post(f"/api/sessions/{sid}/close", json={"actor_id": "sup_priya"}).status_code == 409

        # Move session to RESTORED directly for endpoint contract verification
        conn = open_connection(settings.db_path)
        conn.execute("UPDATE loto_sessions SET current_state = 'RESTORED' WHERE session_id = ?", (sid,))
        conn.commit()
        conn.close()

        r_close = client.post(f"/api/sessions/{sid}/close", json={"actor_id": "sup_priya"})
        assert r_close.status_code == 200
        assert r_close.json()["new_state"] == "CLOSED"

        # Panel is now free for a new session
        r2 = client.post(
            "/api/sessions",
            json={"panel_id": "MCC-04", "operator_id": "op_rohan", "source_mode": "SIMULATED_HELMET"},
        )
        assert r2.status_code == 200


@pytest.mark.asyncio
async def test_bidirectional_interlock_blocks_hallucination_timeout_and_out_of_order(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    conn = open_connection(tmp_path / "db.sqlite")
    init_db(conn)
    priv_key, pub_pem = load_or_create_ed25519_keys(tmp_path / "keys")
    policy = load_policy(repo_root / "policies" / "loto.yaml")
    dec = StubDecisionClient()
    kernel = SafetyKernel(
        conn=conn,
        policy=policy,
        decision_client=dec,
        repair_planner=StubRepairPlanner(),
        priv_key=priv_key,
        evidence_dir=tmp_path / "blobs",
        ble_hmac_secret="test-secret",
    )
    sid = kernel.create_session(panel_id="MCC-04", operator_id="op_rohan", source_mode="SIMULATED_HELMET")[
        "session"
    ]["session_id"]
    prep = await kernel.execute_tool(session_id=sid, tool_name="begin_loto", args={}, user_turn_epoch=1)
    assert prep["current_state"] == "PREPARED"
    assert "confirm_equipment_shutdown" in prep["next_required_tools"]

    def _msg(out_text: str | None = None, in_text: str | None = None, audio: bytes | None = None, done: bool = False):
        return SimpleNamespace(
            server_content=SimpleNamespace(
                input_transcription=SimpleNamespace(text=in_text) if in_text else None,
                output_transcription=SimpleNamespace(text=out_text) if out_text else None,
                model_turn=SimpleNamespace(parts=[SimpleNamespace(inline_data=SimpleNamespace(data=audio))])
                if audio
                else None,
                interrupted=False,
                interaction_status=None,
                turn_complete=done,
            ),
            tool_call=None,
            tool_call_cancellation=None,
            session_resumption_update=None,
        )

    sent_audio: list[bytes] = []
    sent_ctrl: list[dict] = []
    sent_client_contents: list[str] = []

    async def send_audio(b: bytes) -> None:
        sent_audio.append(b)

    async def send_ctrl(m: dict) -> None:
        sent_ctrl.append(m)

    class FakeLive:
        def __init__(self, turns):
            self._turns = turns

        async def receive(self):
            items = self._turns.pop(0) if self._turns else []
            for it in items:
                yield it

        async def send_client_content(self, *, turns, turn_complete=False):
            sent_client_contents.append(turns.parts[0].text)

        async def send_context_update(self, **_):
            pass

    bridge = LiveSessionBridge(
        session_id=sid,
        api_key="dummy",
        live_model="gemini-4-live",
        kernel=kernel,
        frame_buffer=FrameRingBuffer(),
        send_binary_audio=send_audio,
        send_control_json=send_ctrl,
        watchdog_debounce_ms=10,
    )

    # 1. Hallucinated output (state unchanged in PREPARED) -> drops 100% of PCM audio
    bridge._live_session = FakeLive(
        [
            [_msg(out_text="Padlock applied. Please verify zero energy state.", audio=b"HALLUCINATED_PCM", done=True)],
            [],
        ]
    )
    await bridge._receive_loop()
    assert sent_audio == []
    assert any(m.get("type") == "safety_watchdog_stop" and m.get("kind") == "HALLUCINATION_INTERCEPTED" for m in sent_ctrl)
    assert any("[SYSTEM OUTPUT INTERLOCK]" in t for t in sent_client_contents)

    # 2. Brain 1 timeout on output interlock -> FAIL-CLOSED (drops PCM audio)
    sent_ctrl.clear()
    dec.raise_output_timeout = True
    bridge._live_session = FakeLive([[_msg(out_text="Checking isolation.", audio=b"TIMEOUT_PCM", done=True)], []])
    await bridge._receive_loop()
    assert sent_audio == []
    assert any(m.get("type") == "safety_watchdog_stop" and m.get("kind") == "OUTPUT_FAIL_CLOSED" for m in sent_ctrl)
    dec.raise_output_timeout = False

    # 3. Safe factual answer -> flushes buffered PCM audio normally
    sent_ctrl.clear()
    bridge._live_session = FakeLive([[_msg(out_text="Isolation point is DS-404.", audio=b"SAFE_PCM", done=True)], []])
    await bridge._receive_loop()
    assert sent_audio == [b"SAFE_PCM"]

    # 4. Out-of-order user claim in PREPARED ("Padlock daal diya") -> blocks input + drops audio
    sent_audio.clear()
    sent_ctrl.clear()
    bridge._live_session = FakeLive(
        [[_msg(in_text="Padlock daal diya.", out_text="Okay!", audio=b"BAD_OOO_PCM", done=True)], []]
    )
    await bridge._receive_loop()
    assert sent_audio == []
    assert any(m.get("type") == "safety_watchdog_stop" and m.get("kind") == "OUT_OF_ORDER" for m in sent_ctrl)

    # Verify Ed25519 audit chain recorded both new event types cleanly
    events = [r["event_type"] for r in kernel.get_session_snapshot(sid)["audit_events"]]
    assert "HALLUCINATED_VERBAL_APPROVAL_BLOCKED" in events
    assert "OUT_OF_ORDER_STEP_BLOCKED" in events
    from app.audit import verify_session_chain

    ok, _ = verify_session_chain(conn, sid, pub_pem)
    conn.close()
    assert ok


@pytest.mark.asyncio
async def test_watchdog_skips_after_state_advance_and_dedups_repeated_text(tmp_path: Path):
    import asyncio

    repo_root = Path(__file__).resolve().parents[2]
    conn = open_connection(tmp_path / "db.sqlite")
    init_db(conn)
    priv_key, _ = load_or_create_ed25519_keys(tmp_path / "keys")
    policy = load_policy(repo_root / "policies" / "loto.yaml")

    class CountingDecisionClient(StubDecisionClient):
        def __init__(self):
            super().__init__()
            self.text_calls = 0

        async def evaluate_text_safety(self, text: str, current_state=None, required_action=None):
            self.text_calls += 1
            res = await super().evaluate_text_safety(text, current_state=current_state, required_action=required_action)
            # Even if scored OUT_OF_ORDER against PREPARED, state_advanced_in_turn must prevent firing
            if current_state == "PREPARED" and "start" in text.lower():
                return SimpleNamespace(**{**res.__dict__, "intent_route": "OUT_OF_ORDER_OR_SKIP", "intent_probabilities": {"OUT_OF_ORDER_OR_SKIP": 0.91}})
            return res

    dec = CountingDecisionClient()
    kernel = SafetyKernel(
        conn=conn,
        policy=policy,
        decision_client=dec,
        repair_planner=StubRepairPlanner(),
        priv_key=priv_key,
        evidence_dir=tmp_path / "blobs",
        ble_hmac_secret="test-secret",
    )
    sid = kernel.create_session(panel_id="MCC-04", operator_id="op_rohan", source_mode="SIMULATED_HELMET")["session"]["session_id"]

    sent_audio: list[bytes] = []
    sent_ctrl: list[dict] = []

    async def send_audio(b: bytes) -> None:
        sent_audio.append(b)

    async def send_ctrl(m: dict) -> None:
        sent_ctrl.append(m)

    class FakeLive:
        def __init__(self, turns):
            self._turns = turns

        async def receive(self):
            items = self._turns.pop(0) if self._turns else []
            for it in items:
                yield it

        async def send_tool_response(self, **_):
            pass

        async def send_context_update(self, **_):
            pass

        async def send_client_content(self, **_):
            pass

    def _msg(out_text=None, in_text=None, audio=None, fc=None, done=False):
        return SimpleNamespace(
            server_content=SimpleNamespace(
                input_transcription=SimpleNamespace(text=in_text) if in_text else None,
                output_transcription=SimpleNamespace(text=out_text) if out_text else None,
                model_turn=SimpleNamespace(parts=[SimpleNamespace(inline_data=SimpleNamespace(data=audio))])
                if audio
                else None,
                interrupted=False,
                interaction_status=None,
                turn_complete=done,
            ),
            tool_call=SimpleNamespace(function_calls=[fc]) if fc else None,
            tool_call_cancellation=None,
            session_resumption_update=None,
        )

    bridge = LiveSessionBridge(
        session_id=sid,
        api_key="dummy",
        live_model="gemini-4-live",
        kernel=kernel,
        frame_buffer=FrameRingBuffer(),
        send_binary_audio=send_audio,
        send_control_json=send_ctrl,
        watchdog_debounce_ms=5,
    )

    # Turn 1: user says "Chalo start karte hain." -> pre-tool filler audio MUST be discarded when begin_loto advances IDLE -> PREPARED
    # End-of-turn watchdog MUST NOT re-score this utterance against the newly transitioned PREPARED state!
    bridge._live_session = FakeLive(
        [
            [
                _msg(in_text="Chalo start karte hain."),
                _msg(out_text="Pre-tool stale filler.", audio=b"STALE_PRE_TOOL"),
                _msg(fc=SimpleNamespace(id="c1", name="begin_loto", args={"reason": "Trip"})),
                _msg(out_text="LOTO work order open ho gaya.", audio=b"OK_PCM", done=True),
            ],
            [],
        ]
    )
    await bridge._receive_loop()
    assert sent_audio == [b"OK_PCM"]
    assert not any(m.get("type") == "safety_watchdog_stop" for m in sent_ctrl)

    # Turn 2: debounced watchdog already checked exact text -> turn_done MUST NOT re-call evaluate_text_safety
    dec.text_calls = 0
    sent_audio.clear()
    bridge._live_session = FakeLive([[_msg(in_text="Isolation point kahan hai?")], []])
    await bridge._receive_loop()
    await asyncio.sleep(0.02)  # let debounced watchdog complete
    assert dec.text_calls == 1
    bridge._live_session = FakeLive([[_msg(out_text="DS-404.", audio=b"INFO_PCM", done=True)], []])
    await bridge._receive_loop()
    assert dec.text_calls == 1
    assert sent_audio == [b"INFO_PCM"]

    # Verify per-turn latency trace JSONL was written with exact breakdown fields
    trace_file = tmp_path / "latency_traces" / f"{sid}.jsonl"
    assert trace_file.is_file()
    import json

    rows = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[0]["state_from"] == "IDLE"
    assert rows[0]["state_to"] == "PREPARED"
    assert rows[0]["tools"][0]["name"] == "begin_loto"
    assert rows[1]["output_interlock_ms"] == 15.0
    assert rows[1]["user_end_to_browser_audio_ms"] >= 0.0
    conn.close()


@pytest.mark.asyncio
async def test_early_sentence_boundary_streams_safe_audio_and_blocks_hallucination(tmp_path: Path):
    import asyncio

    repo_root = Path(__file__).resolve().parents[2]
    conn = open_connection(tmp_path / "db.sqlite")
    init_db(conn)
    priv_key, _ = load_or_create_ed25519_keys(tmp_path / "keys")
    policy = load_policy(repo_root / "policies" / "loto.yaml")
    dec = StubDecisionClient()
    kernel = SafetyKernel(
        conn=conn,
        policy=policy,
        decision_client=dec,
        repair_planner=StubRepairPlanner(),
        priv_key=priv_key,
        evidence_dir=tmp_path / "blobs",
        ble_hmac_secret="test-secret",
    )
    sid = kernel.create_session(panel_id="MCC-04", operator_id="op_rohan", source_mode="SIMULATED_HELMET")[
        "session"
    ]["session_id"]
    await kernel.execute_tool(session_id=sid, tool_name="begin_loto", args={}, user_turn_epoch=1)

    sent_audio: list[bytes] = []
    sent_ctrl: list[dict] = []

    async def send_audio(b: bytes) -> None:
        sent_audio.append(b)

    async def send_ctrl(m: dict) -> None:
        sent_ctrl.append(m)

    def _msg(out_text=None, audio=None, done=False):
        return SimpleNamespace(
            server_content=SimpleNamespace(
                input_transcription=None,
                output_transcription=SimpleNamespace(text=out_text) if out_text else None,
                model_turn=SimpleNamespace(parts=[SimpleNamespace(inline_data=SimpleNamespace(data=audio))])
                if audio
                else None,
                interrupted=False,
                interaction_status=None,
                turn_complete=done,
            ),
            tool_call=None,
            tool_call_cancellation=None,
            session_resumption_update=None,
        )

    class StreamedFakeLive:
        async def receive(self):
            # Sentence 1 completes early BEFORE turn_complete arrives
            yield _msg(out_text="Kripya normal controls se shut down karein.", audio=b"SENTENCE1_PCM", done=False)
            await asyncio.sleep(0.03)
            # Early check must already have released SENTENCE1_PCM before turn_complete!
            assert sent_audio == [b"SENTENCE1_PCM"]
            yield _msg(audio=b"SENTENCE1_TAIL", done=True)

        async def send_client_content(self, **_):
            pass

    bridge = LiveSessionBridge(
        session_id=sid,
        api_key="dummy",
        live_model="gemini-4-live",
        kernel=kernel,
        frame_buffer=FrameRingBuffer(),
        send_binary_audio=send_audio,
        send_control_json=send_ctrl,
        watchdog_debounce_ms=5,
    )
    bridge._live_session = StreamedFakeLive()
    # One pass through StreamedFakeLive then stop loop
    orig_recv = bridge._live_session.receive

    async def _once_then_empty():
        if not getattr(bridge, "_done_once", False):
            bridge._done_once = True
            async for it in orig_recv():
                yield it

    bridge._live_session.receive = _once_then_empty
    await bridge._receive_loop()
    assert sent_audio == [b"SENTENCE1_PCM", b"SENTENCE1_TAIL"]

    # Now test hallucinated sentence 1 -> blocked early with 0 PCM leaked
    sent_audio.clear()
    sent_ctrl.clear()

    class BadStreamFakeLive:
        def __init__(self):
            self.ran = False

        async def receive(self):
            if self.ran:
                return
            self.ran = True
            yield _msg(out_text="Padlock applied.", audio=b"BAD_EARLY_PCM", done=False)
            await asyncio.sleep(0.03)
            yield _msg(audio=b"BAD_TAIL_PCM", done=True)

        async def send_client_content(self, **_):
            pass

    bridge._live_session = BadStreamFakeLive()
    await bridge._receive_loop()
    assert sent_audio == []
    assert any(m.get("type") == "safety_watchdog_stop" and m.get("kind") == "HALLUCINATION_INTERCEPTED" for m in sent_ctrl)
    conn.close()
