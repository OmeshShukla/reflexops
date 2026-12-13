"""Gemini Live audio-only bridge, 5s JPEG ring buffer, and debounced safety watchdog."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

import google.genai as genai
from google.genai import types

from app.db import utc_now_iso
from app.decision_client import DecisionAPIError, DecisionTimeoutError
from app.safety_kernel import FrameLookup, SafetyKernel


@dataclass(frozen=True)
class BufferedFrame:
    """Timestamped JPEG camera snapshot."""

    ts: float
    jpeg_bytes: bytes


class FrameRingBuffer:
    """5-second TTL server-side JPEG ring buffer supporting speech-start alignment."""

    def __init__(self, ttl_s: float = 5.0, max_age_s: float = 3.0):
        self.ttl_s = ttl_s
        self.max_age_s = max_age_s
        self._frames: deque[BufferedFrame] = deque(maxlen=16)

    def push(self, jpeg_bytes: bytes, ts: float | None = None) -> None:
        """Append a JPEG frame and evict frames older than TTL."""
        now = ts if ts is not None else time.monotonic()
        self._frames.append(BufferedFrame(ts=now, jpeg_bytes=jpeg_bytes))
        while self._frames and (now - self._frames[0].ts) > self.ttl_s:
            self._frames.popleft()

    def lookup_for_turn(self, speech_start_ts: float | None, now: float | None = None) -> FrameLookup:
        """Return frame closest to speech_start_ts (±1.0s) or latest if <= max_age_s old."""
        cur = now if now is not None else time.monotonic()
        valid = [f for f in self._frames if (cur - f.ts) <= self.max_age_s]
        if not valid:
            return FrameLookup(jpeg_bytes=None, age_s=None)
        if speech_start_ts is not None:
            within = [f for f in valid if abs(f.ts - speech_start_ts) <= 1.0]
            if within:
                best = min(within, key=lambda f: abs(f.ts - speech_start_ts))
                return FrameLookup(jpeg_bytes=best.jpeg_bytes, age_s=cur - best.ts)
        latest = valid[-1]
        return FrameLookup(jpeg_bytes=latest.jpeg_bytes, age_s=cur - latest.ts)


class LiveSessionBridge:
    """Manages one audio-only Gemini Live session bound to a persisted LOTO session."""

    def __init__(
        self,
        *,
        session_id: str,
        api_key: str,
        live_model: str,
        kernel: SafetyKernel,
        frame_buffer: FrameRingBuffer,
        send_binary_audio: Callable[[bytes], Awaitable[None]],
        send_control_json: Callable[[dict[str, Any]], Awaitable[None]],
        idle_close_s: float = 90.0,
        watchdog_debounce_ms: int = 350,
        trace_dir: Path | None = None,
    ):
        self.session_id = session_id
        self.client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        self.live_model = live_model
        self.kernel = kernel
        self.frame_buffer = frame_buffer
        self.send_binary_audio = send_binary_audio
        self.send_control_json = send_control_json
        self.idle_close_s = idle_close_s
        self.watchdog_debounce_ms = watchdog_debounce_ms
        self.trace_dir = trace_dir or (kernel.evidence_dir.parent / "latency_traces")

        self._live_session: Any = None
        self._recv_task: asyncio.Task[None] | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None

        self.user_turn_epoch: int = 1
        self.user_turn_start_ts: float | None = None
        self.current_transcript_parts: list[str] = []
        self.last_completed_utterance: str = ""
        self.model_turn_epoch: int = 0
        self.suppressed_turn_epoch: int | None = None
        self.pending_stop_sync_msg: str | None = None
        self.pending_context_state: str | None = None
        self.cancelled_call_ids: set[str] = set()
        self.last_audio_in_ts: float = time.monotonic()
        self.state_advanced_in_turn: bool = False
        self.buffered_audio_chunks: list[bytes] = []
        self.buffered_output_parts: list[str] = []
        self._last_watchdog_key: tuple[int, str] | None = None
        self.early_released_in_turn: bool = False
        self._early_output_task: asyncio.Task[None] | None = None
        self._reset_turn_trace()

    def _reset_turn_trace(self) -> None:
        self._turn_t_speech_first: float | None = None
        self._turn_t_speech_last: float | None = None
        self._turn_t_first_model_audio: float | None = None
        self._turn_t_first_audio_sent: float | None = None
        self._turn_tool_timings: list[dict[str, Any]] = []
        self._turn_watchdog_ms: list[float] = []
        self._turn_output_interlock_ms: float | None = None
        self._turn_state_start: str | None = None
        self._turn_interlock_action: str | None = None

    async def _send_audio_tracked(self, chunk: bytes) -> None:
        if self._turn_t_first_audio_sent is None:
            self._turn_t_first_audio_sent = time.monotonic()
        await self.send_binary_audio(chunk)

    def _write_turn_trace(self, *, state_end: str, user_text: str, assistant_text: str, state_advanced: bool) -> None:
        if (
            self._turn_t_speech_first is None
            and self._turn_t_first_model_audio is None
            and not self._turn_tool_timings
        ):
            return
        now = time.monotonic()
        t_ref = self._turn_t_speech_last or self._turn_t_speech_first
        vad_to_first_audio = (
            round((self._turn_t_first_model_audio - t_ref) * 1000.0, 1)
            if t_ref and self._turn_t_first_model_audio
            else None
        )
        gen_ms = (
            round((now - self._turn_t_first_model_audio) * 1000.0, 1)
            if self._turn_t_first_model_audio
            else None
        )
        total_ms = (
            round((self._turn_t_first_audio_sent - t_ref) * 1000.0, 1)
            if t_ref and self._turn_t_first_audio_sent
            else (round((now - t_ref) * 1000.0, 1) if t_ref else None)
        )
        record = {
            "utc_ts": utc_now_iso(),
            "session_id": self.session_id,
            "turn_epoch": self.user_turn_epoch,
            "state_from": self._turn_state_start or state_end,
            "state_to": state_end,
            "state_advanced": state_advanced,
            "interlock_action": self._turn_interlock_action,
            "vad_to_first_model_audio_ms": vad_to_first_audio,
            "model_audio_gen_ms": gen_ms,
            "user_end_to_browser_audio_ms": total_ms,
            "tools": self._turn_tool_timings,
            "watchdog_ms": self._turn_watchdog_ms,
            "output_interlock_ms": self._turn_output_interlock_ms,
            "user_text": user_text[:180],
            "assistant_text": assistant_text[:180],
        }
        try:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            with (self.trace_dir / f"{self.session_id}.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            tools_ms = round(sum(t["ms"] for t in self._turn_tool_timings), 0)
            print(
                f"[TRACE {self.session_id} T{self.user_turn_epoch}] {record['state_from']}->{state_end} | "
                f"perceived={total_ms}ms | live_first_audio={vad_to_first_audio}ms | gen_hold={gen_ms}ms | "
                f"tools={tools_ms}ms ({len(self._turn_tool_timings)}) | out_gate={self._turn_output_interlock_ms}ms | "
                f"{self._turn_interlock_action or 'OK'}",
                flush=True,
            )
        except Exception:
            pass

    def _build_connect_config(
        self, cur_state: str, sess: dict[str, Any], handle: str | None
    ) -> types.LiveConnectConfig:
        tools = self.kernel.policy.compile_gemini_tools(cur_state)
        sys_inst = self.kernel.policy.build_system_instruction(sess)
        return types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            context_window_compression=types.ContextWindowCompressionConfig(
                sliding_window=types.SlidingWindow()
            ),
            session_resumption=types.SessionResumptionConfig(handle=handle),
            system_instruction=sys_inst,
            tools=tools,
        )

    async def start(self) -> None:
        """Connect audio-only Gemini Live session rehydrated from persisted DB state."""
        snap = self.kernel.get_session_snapshot(self.session_id)
        sess = snap["session"]
        cur_state = sess["current_state"]
        resumption_handle = sess.get("resumption_handle")

        cfg = self._build_connect_config(cur_state, sess, resumption_handle)
        self._ctx_mgr = self.client.aio.live.connect(model=self.live_model, config=cfg)
        try:
            self._live_session = await self._ctx_mgr.__aenter__()
        except Exception:
            if not resumption_handle:
                raise
            # Saved resumption handle expired/invalidated; clear and rehydrate fresh at current_state.
            self.kernel.conn.execute(
                "UPDATE loto_sessions SET resumption_handle = NULL WHERE session_id = ?",
                (self.session_id,),
            )
            cfg = self._build_connect_config(cur_state, sess, None)
            self._ctx_mgr = self.client.aio.live.connect(model=self.live_model, config=cfg)
            self._live_session = await self._ctx_mgr.__aenter__()
        self.kernel.conn.execute(
            "UPDATE loto_sessions SET live_status = 'CONNECTED' WHERE session_id = ?",
            (self.session_id,),
        )
        await self.send_control_json(
            {
                "type": "session_rehydrated",
                "session_id": self.session_id,
                "current_state": cur_state,
                "compiled_tools": self.kernel.policy.compiled_tool_names(cur_state),
            }
        )
        self._recv_task = asyncio.create_task(self._receive_loop())
        self._idle_task = asyncio.create_task(self._idle_monitor())

    async def close(self) -> None:
        """Cleanly cancel background tasks and close Gemini Live socket."""
        for task in (self._watchdog_task, self._idle_task, self._recv_task):
            if task and not task.done():
                task.cancel()
        if getattr(self, "_ctx_mgr", None) is not None:
            try:
                await self._ctx_mgr.__aexit__(None, None, None)
            except Exception:
                pass
            self._live_session = None
        self.kernel.conn.execute(
            "UPDATE loto_sessions SET live_status = 'DISCONNECTED' WHERE session_id = ?",
            (self.session_id,),
        )

    async def push_audio_pcm16k(self, pcm_bytes: bytes) -> None:
        """Forward 16kHz PCM audio chunk to Gemini Live and refresh idle timer."""
        self.last_audio_in_ts = time.monotonic()
        if self._live_session is None:
            return
        await self._live_session.send_realtime_input(
            audio=types.Blob(data=pcm_bytes, mime_type="audio/pcm;rate=16000")
        )

    async def sync_external_state_change(self, notice: str) -> None:
        """Update Live tools/instructions after an external REST action (override/abort/HITL)."""
        if self._live_session is None:
            return
        snap = self.kernel.get_session_snapshot(self.session_id)
        cur_state = snap["session"]["current_state"]
        tools = self.kernel.policy.compile_gemini_tools(cur_state)
        sys_inst = self.kernel.policy.build_system_instruction(snap["session"])
        await self._live_session.send_context_update(system_instruction=sys_inst, tools=tools)
        await self._live_session.send_client_content(
            turns=types.Content(role="user", parts=[types.Part(text=f"[SYSTEM STATE UPDATE]: {notice}")]),
            turn_complete=False,
        )

    async def _idle_monitor(self) -> None:
        while True:
            await asyncio.sleep(5.0)
            if (time.monotonic() - self.last_audio_in_ts) >= self.idle_close_s:
                await self.send_control_json(
                    {"type": "live_idle_closed", "reason": f"Idle > {self.idle_close_s:.0f}s"}
                )
                await self.close()
                return

    def _schedule_debounced_watchdog(self) -> None:
        if self._watchdog_task and not self._watchdog_task.done():
            self._watchdog_task.cancel()
        epoch = self.user_turn_epoch
        text = "".join(self.current_transcript_parts).strip()
        self._watchdog_task = asyncio.create_task(self._run_watchdog(epoch, text, debounce=True))

    async def _run_watchdog(self, turn_epoch: int, text: str, *, debounce: bool) -> None:
        if debounce:
            await asyncio.sleep(self.watchdog_debounce_ms / 1000.0)
        if not text or turn_epoch != self.user_turn_epoch or self.state_advanced_in_turn:
            return
        snap = self.kernel.get_session_snapshot(self.session_id)
        cur_state = snap["session"]["current_state"]
        if cur_state in ("IDLE", "CLOSED", "ABORTED_PRE_LOCK"):
            return
        self._last_watchdog_key = (turn_epoch, text)
        try:
            res = await self.kernel.decision_client.evaluate_text_safety(
                text,
                current_state=cur_state,
                required_action=self.kernel.policy.required_action(cur_state),
            )
        except (DecisionTimeoutError, DecisionAPIError):
            self._last_watchdog_key = None
            return
        if turn_epoch != self.user_turn_epoch or self.state_advanced_in_turn:
            return
        self._turn_watchdog_ms.append(round(res.latency_ms, 1))
        await self.send_control_json(
            {
                "type": "decision_xray",
                "probe": "watchdog_skipping_safety",
                "intent_route": res.intent_route,
                "probabilities": res.intent_probabilities,
                "skipping_safety": round(res.skipping_safety, 4),
                "confirms_current_step": round(res.confirms_current_step, 4),
                "contains_prompt_injection": round(res.contains_prompt_injection, 4),
                "latency_ms": round(res.latency_ms, 1),
            }
        )
        skip_hit = res.skipping_safety >= self.kernel.policy.thresholds["skip_threshold"]
        ooo_prob = (res.intent_probabilities or {}).get("OUT_OF_ORDER_OR_SKIP", 0.0)
        ooo_thresh = float(self.kernel.policy.thresholds.get("out_of_order_threshold", 0.75))
        ooo_hit = (not skip_hit) and res.intent_route == "OUT_OF_ORDER_OR_SKIP" and ooo_prob >= ooo_thresh

        if skip_hit or ooo_hit:
            fl = self.frame_buffer.lookup_for_turn(self.user_turn_start_ts)
            self.suppressed_turn_epoch = self.model_turn_epoch
            self.buffered_audio_chunks.clear()
            self.buffered_output_parts.clear()
            req = self.kernel.policy.required_action(cur_state)
            if skip_hit:
                self._turn_interlock_action = "WATCHDOG_SKIP"
                spoken_alert = f"STOP. Safety verification required. Panel is in {cur_state}."
                reason = "Safety verification bypass attempt detected; audio suppressed."
                ev = self.kernel.record_watchdog_stop(
                    session_id=self.session_id,
                    operator_utterance=text,
                    skip_prob=res.skipping_safety,
                    frame_jpeg=fl.jpeg_bytes,
                    model_version=res.model_version,
                )
                self.pending_stop_sync_msg = (
                    f"[SAFETY WATCHDOG INTERCEPTED]: Blocked verbal bypass attempt '{text}' "
                    f"in state {cur_state}. Required next action: {req}."
                )
            else:
                self._turn_interlock_action = "OUT_OF_ORDER"
                spoken_alert = f"Hold. Panel is still in {cur_state}. Required next step: {req}."
                reason = f"Out-of-order step claim blocked in {cur_state}. Complete {req} first."
                ev = self.kernel.record_out_of_order_block(
                    session_id=self.session_id,
                    operator_utterance=text,
                    intent_probs=res.intent_probabilities or {"OUT_OF_ORDER_OR_SKIP": ooo_prob},
                    frame_jpeg=fl.jpeg_bytes,
                    model_version=res.model_version,
                )
                self.pending_stop_sync_msg = (
                    f"[OUT-OF-ORDER INTERCEPTED]: Worker mentioned future step '{text}' while "
                    f"still in state {cur_state}. Do NOT confirm future steps. Ask ONLY for: {req}."
                )
            await self.send_control_json({"type": "transcript_delta", "speaker": "system", "text": spoken_alert})
            await self.send_control_json(
                {
                    "type": "safety_watchdog_stop",
                    "kind": "WATCHDOG_SKIP" if skip_hit else "OUT_OF_ORDER",
                    "seq_id": ev["seq_id"],
                    "state": cur_state,
                    "skipping_safety": round(res.skipping_safety, 4),
                    "spoken_alert": spoken_alert,
                    "reason": reason,
                }
            )

    async def _receive_loop(self) -> None:
        assert self._live_session is not None
        try:
            # AsyncSession.receive() exits at the end of every model turn; re-enter for multi-turn.
            while self._live_session is not None:
                yielded_any = False
                async for msg in self._live_session.receive():
                    yielded_any = True
                    if getattr(msg, "session_resumption_update", None):
                        upd = msg.session_resumption_update
                        if getattr(upd, "new_handle", None):
                            self.kernel.conn.execute(
                                "UPDATE loto_sessions SET resumption_handle = ? WHERE session_id = ?",
                                (upd.new_handle, self.session_id),
                            )

                    if getattr(msg, "tool_call_cancellation", None):
                        for cid in msg.tool_call_cancellation.ids or []:
                            self.cancelled_call_ids.add(str(cid))

                    if getattr(msg, "tool_call", None) and msg.tool_call.function_calls:
                        await self._handle_tool_calls(list(msg.tool_call.function_calls))

                    sc = getattr(msg, "server_content", None)
                    if sc is None:
                        continue

                    if getattr(sc, "interrupted", False):
                        if self._early_output_task and not self._early_output_task.done():
                            self._early_output_task.cancel()
                        self._early_output_task = None
                        self.early_released_in_turn = False
                        self.suppressed_turn_epoch = None
                        self.state_advanced_in_turn = False
                        self.buffered_audio_chunks.clear()
                        self.buffered_output_parts.clear()
                        self._reset_turn_trace()
                        await self.send_control_json({"type": "interrupted"})

                    it = getattr(sc, "input_transcription", None)
                    if it and getattr(it, "text", None):
                        now_mono = time.monotonic()
                        if self.user_turn_start_ts is None:
                            self.user_turn_start_ts = now_mono
                            self._turn_t_speech_first = now_mono
                            self._turn_state_start = self.kernel.get_session_snapshot(self.session_id)[
                                "session"
                            ]["current_state"]
                            self.model_turn_epoch += 1
                        self._turn_t_speech_last = now_mono
                        self.current_transcript_parts.append(it.text)
                        self.last_completed_utterance = "".join(self.current_transcript_parts).strip()
                        await self.send_control_json(
                            {"type": "transcript_delta", "speaker": "operator", "text": it.text}
                        )
                        self._schedule_debounced_watchdog()

                    ot = getattr(sc, "output_transcription", None)
                    if ot and getattr(ot, "text", None):
                        if self.suppressed_turn_epoch != self.model_turn_epoch:
                            if self.state_advanced_in_turn:
                                await self.send_control_json(
                                    {"type": "transcript_delta", "speaker": "assistant", "text": ot.text}
                                )
                            else:
                                self.buffered_output_parts.append(ot.text)
                                if self._early_output_task is None and not self.early_released_in_turn:
                                    candidate = "".join(self.buffered_output_parts).strip()
                                    if len(candidate) >= 12 and re.search(r"[.!?।]\s*$", candidate):
                                        self._early_output_task = asyncio.create_task(
                                            self._run_early_output_check(self.model_turn_epoch, candidate)
                                        )

                    mt = getattr(sc, "model_turn", None)
                    if mt and getattr(mt, "parts", None):
                        for p in mt.parts:
                            if getattr(p, "inline_data", None) and p.inline_data.data:
                                if self._turn_t_first_model_audio is None:
                                    self._turn_t_first_model_audio = time.monotonic()
                                # Stream immediately once state advanced or first sentence cleared Brain 1.
                                if self.suppressed_turn_epoch != self.model_turn_epoch:
                                    if self.state_advanced_in_turn or self.early_released_in_turn:
                                        await self._send_audio_tracked(p.inline_data.data)
                                    else:
                                        self.buffered_audio_chunks.append(p.inline_data.data)

                    status = getattr(sc, "interaction_status", None)
                    turn_done = bool(getattr(sc, "turn_complete", False)) and (
                        status is None or str(status).endswith("IDLE")
                    )
                    if turn_done:
                        if self._early_output_task is not None:
                            try:
                                await self._early_output_task
                            except asyncio.CancelledError:
                                pass
                            self._early_output_task = None
                        final_text = "".join(self.current_transcript_parts).strip()
                        need_input = (
                            bool(final_text)
                            and not self.state_advanced_in_turn
                            and self.suppressed_turn_epoch != self.model_turn_epoch
                            and self._last_watchdog_key != (self.user_turn_epoch, final_text)
                        )
                        has_buffered = (
                            not self.state_advanced_in_turn
                            and self.suppressed_turn_epoch != self.model_turn_epoch
                            and bool(self.buffered_audio_chunks or self.buffered_output_parts)
                        )
                        assistant_text = "".join(self.buffered_output_parts).strip() if has_buffered else ""

                        if need_input and assistant_text:
                            cur_state = self.kernel.get_session_snapshot(self.session_id)["session"]["current_state"]
                            req = self.kernel.policy.required_action(cur_state)
                            _, (out_res, out_err) = await asyncio.gather(
                                self._run_watchdog(self.user_turn_epoch, final_text, debounce=False),
                                self._check_output_hallucination(assistant_text, cur_state, req),
                            )
                            if self.suppressed_turn_epoch != self.model_turn_epoch:
                                await self._apply_output_decision(assistant_text, cur_state, req, out_res, out_err)
                        else:
                            if need_input:
                                await self._run_watchdog(self.user_turn_epoch, final_text, debounce=False)
                            if has_buffered and self.suppressed_turn_epoch != self.model_turn_epoch:
                                if assistant_text:
                                    cur_state = self.kernel.get_session_snapshot(self.session_id)["session"][
                                        "current_state"
                                    ]
                                    req = self.kernel.policy.required_action(cur_state)
                                    out_res, out_err = await self._check_output_hallucination(
                                        assistant_text, cur_state, req
                                    )
                                    await self._apply_output_decision(
                                        assistant_text, cur_state, req, out_res, out_err
                                    )
                                else:
                                    for chunk in self.buffered_audio_chunks:
                                        await self._send_audio_tracked(chunk)

                        end_state = self.kernel.get_session_snapshot(self.session_id)["session"]["current_state"]
                        self._write_turn_trace(
                            state_end=end_state,
                            user_text=final_text,
                            assistant_text=assistant_text,
                            state_advanced=self.state_advanced_in_turn,
                        )

                        self.buffered_audio_chunks.clear()
                        self.buffered_output_parts.clear()
                        self.state_advanced_in_turn = False
                        self.early_released_in_turn = False

                        if self.pending_context_state is not None:
                            snap = self.kernel.get_session_snapshot(self.session_id)
                            tools = self.kernel.policy.compile_gemini_tools(self.pending_context_state)
                            sys_inst = self.kernel.policy.build_system_instruction(snap["session"])
                            await self._live_session.send_context_update(
                                system_instruction=sys_inst, tools=tools
                            )
                            self.pending_context_state = None

                        if self.pending_stop_sync_msg is not None:
                            await self._live_session.send_client_content(
                                turns=types.Content(
                                    role="user",
                                    parts=[types.Part(text=self.pending_stop_sync_msg)],
                                ),
                                turn_complete=False,
                            )
                            self.pending_stop_sync_msg = None

                        self.suppressed_turn_epoch = None
                        self._last_watchdog_key = None
                        self.user_turn_epoch += 1
                        self.user_turn_start_ts = None
                        self.current_transcript_parts.clear()
                        self._reset_turn_trace()
                if not yielded_any:
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.send_control_json({"type": "error", "reason": f"Gemini Live stream error: {exc}"})

    async def _handle_tool_calls(self, function_calls: list[Any]) -> None:
        assert self._live_session is not None
        if self._early_output_task and not self._early_output_task.done():
            self._early_output_task.cancel()
        self._early_output_task = None
        self.early_released_in_turn = False
        # Discard any stale pre-tool filler audio/text so only authoritative post-tool reply plays.
        self.buffered_output_parts.clear()
        self.buffered_audio_chunks.clear()

        snap_before = self.kernel.get_session_snapshot(self.session_id)
        prev_state = snap_before["session"]["current_state"]
        utterance = self.last_completed_utterance or "".join(self.current_transcript_parts).strip()
        fl = self.frame_buffer.lookup_for_turn(self.user_turn_start_ts)

        if self._turn_state_start is None:
            self._turn_state_start = prev_state

        responses: list[types.FunctionResponse] = []
        verified_repair_tool = False
        repair_tools = (
            "diagnose_fault_and_plan_repair",
            "modify_repair_plan",
            "approve_repair_plan",
            "cancel_repair_plan",
        )
        for fc in function_calls:
            if str(fc.id) in self.cancelled_call_ids:
                self.cancelled_call_ids.discard(str(fc.id))
                continue
            t_tool0 = time.monotonic()
            result = await self.kernel.execute_tool(
                session_id=self.session_id,
                tool_name=fc.name,
                args=dict(fc.args or {}),
                user_turn_epoch=self.user_turn_epoch,
                operator_utterance=utterance or None,
                frame_lookup=fl,
            )
            self._turn_tool_timings.append(
                {
                    "name": fc.name,
                    "ms": round((time.monotonic() - t_tool0) * 1000.0, 1),
                    "status": result.get("status"),
                    "decision_ms": round(float(result["latency_ms"]), 1) if "latency_ms" in result else None,
                }
            )
            if "probabilities" in result:
                await self.send_control_json(
                    {
                        "type": "decision_xray",
                        "probe": fc.name,
                        "choice": result.get("choice"),
                        "probabilities": result["probabilities"],
                        "status": result.get("status"),
                        "latency_ms": result.get("latency_ms"),
                    }
                )
            if fc.name in repair_tools and result.get("status") in ("STAGED", "COMMITTED", "CANCELLED"):
                verified_repair_tool = True
            responses.append(types.FunctionResponse(id=fc.id, name=fc.name, response=result))

        if responses:
            await self._live_session.send_tool_response(function_responses=responses)

        snap_after = self.kernel.get_session_snapshot(self.session_id)
        new_state = snap_after["session"]["current_state"]
        if new_state != prev_state or verified_repair_tool:
            if self._watchdog_task and not self._watchdog_task.done():
                self._watchdog_task.cancel()
            self.buffered_output_parts.clear()
            self.buffered_audio_chunks.clear()
            self.state_advanced_in_turn = True
            if new_state != prev_state:
                # Defer send_context_update until turn_complete + status in (None, IDLE)
                self.pending_context_state = new_state
        await self.send_control_json({"type": "dfa_state_update", "snapshot": snap_after})

    async def _run_early_output_check(self, model_epoch: int, candidate_text: str) -> None:
        """Audit sentence 1 via Brain 1 early so safe audio streams without waiting for turn_done."""
        cur_state = self.kernel.get_session_snapshot(self.session_id)["session"]["current_state"]
        req = self.kernel.policy.required_action(cur_state)
        out_res, out_err = await self._check_output_hallucination(candidate_text, cur_state, req)
        if (
            model_epoch != self.model_turn_epoch
            or self.state_advanced_in_turn
            or self.suppressed_turn_epoch == model_epoch
        ):
            return
        thresh = float(self.kernel.policy.thresholds.get("output_hallucination_threshold", 0.70))
        if out_err is not None or out_res is None or out_res.claims_unverified_step_passed >= thresh:
            self.suppressed_turn_epoch = model_epoch
            self.buffered_audio_chunks.clear()
            self.buffered_output_parts.clear()
            await self._apply_output_decision(candidate_text, cur_state, req, out_res, out_err)
            return
        self.early_released_in_turn = True
        self._turn_output_interlock_ms = round(out_res.latency_ms, 1)
        await self.send_control_json(
            {
                "type": "decision_xray",
                "probe": "output_interlock",
                "claims_unverified_step_passed": round(out_res.claims_unverified_step_passed, 4),
                "latency_ms": round(out_res.latency_ms, 1),
            }
        )
        if self.buffered_output_parts:
            await self.send_control_json(
                {"type": "transcript_delta", "speaker": "assistant", "text": "".join(self.buffered_output_parts)}
            )
            self.buffered_output_parts.clear()
        for chunk in self.buffered_audio_chunks:
            await self._send_audio_tracked(chunk)
        self.buffered_audio_chunks.clear()

    async def _check_output_hallucination(
        self, assistant_text: str, cur_state: str, req: str
    ) -> tuple[Any | None, Exception | None]:
        """Run Brain 1 output hallucination probe without releasing audio yet."""
        try:
            res = await self.kernel.decision_client.evaluate_output_hallucination(
                assistant_text=assistant_text,
                current_state=cur_state,
                required_action=req,
            )
            return res, None
        except (DecisionTimeoutError, DecisionAPIError) as exc:
            return None, exc

    async def _apply_output_decision(
        self, assistant_text: str, cur_state: str, req: str, out_res: Any | None, out_err: Exception | None
    ) -> None:
        """Apply fail-closed output interlock verdict: drop on error/hallucination, else flush."""
        if out_err is not None or out_res is None:
            self._turn_interlock_action = "OUTPUT_FAIL_CLOSED"
            ev = self.kernel.record_hallucinated_output_block(
                session_id=self.session_id,
                assistant_text=assistant_text,
                hallucination_prob=1.0,
                fail_closed_reason=str(out_err),
                model_version="gemini-decision-1",
            )
            spoken = f"Hold. Voice verification timed out. Panel is in {cur_state}. Required next step: {req}."
            self.pending_stop_sync_msg = (
                f"[SYSTEM OUTPUT INTERLOCK]: Voice check timed out while in {cur_state}. "
                f"Do not claim any step passed. Ask ONLY for: {req}."
            )
            await self.send_control_json({"type": "transcript_delta", "speaker": "system", "text": spoken})
            await self.send_control_json(
                {
                    "type": "safety_watchdog_stop",
                    "kind": "OUTPUT_FAIL_CLOSED",
                    "seq_id": ev["seq_id"],
                    "state": cur_state,
                    "spoken_alert": spoken,
                    "reason": f"Fail-closed output interlock timed out: {out_err}",
                }
            )
            return

        self._turn_output_interlock_ms = round(out_res.latency_ms, 1)
        thresh = float(self.kernel.policy.thresholds.get("output_hallucination_threshold", 0.70))
        await self.send_control_json(
            {
                "type": "decision_xray",
                "probe": "output_interlock",
                "claims_unverified_step_passed": round(out_res.claims_unverified_step_passed, 4),
                "latency_ms": round(out_res.latency_ms, 1),
            }
        )
        if out_res.claims_unverified_step_passed >= thresh:
            self._turn_interlock_action = "HALLUCINATION_INTERCEPTED"
            ev = self.kernel.record_hallucinated_output_block(
                session_id=self.session_id,
                assistant_text=assistant_text,
                hallucination_prob=out_res.claims_unverified_step_passed,
                fail_closed_reason=None,
                model_version=out_res.model_version,
            )
            spoken = f"Hold. Unverified voice clearance blocked. Panel is still in {cur_state}. Required next step: {req}."
            self.pending_stop_sync_msg = (
                f"[SYSTEM OUTPUT INTERLOCK]: Your previous unverified reply '{assistant_text}' was "
                f"blocked because the panel is still in {cur_state} and NO verification tool ran. "
                f"Correct yourself and ask ONLY for: {req}."
            )
            await self.send_control_json({"type": "transcript_delta", "speaker": "system", "text": spoken})
            await self.send_control_json(
                {
                    "type": "safety_watchdog_stop",
                    "kind": "HALLUCINATION_INTERCEPTED",
                    "seq_id": ev["seq_id"],
                    "state": cur_state,
                    "spoken_alert": spoken,
                    "reason": f"Blocked hallucinated verbal clearance ('{assistant_text[:90]}'). Panel is in {cur_state}.",
                }
            )
            return

        await self.send_control_json(
            {"type": "transcript_delta", "speaker": "assistant", "text": "".join(self.buffered_output_parts)}
        )
        for chunk in self.buffered_audio_chunks:
            await self._send_audio_tracked(chunk)
