import { useCallback, useEffect, useRef, useState } from "react";
import {
  abortSession,
  blobUrl,
  closeSession,
  createSession,
  decideRepairPlan,
  evidenceBundleUrl,
  getSession,
  listSessions,
  overrideVisualGate,
  recordBleReading,
  simulatedFrameUrl,
  wsFieldUrl,
  type SessionRecord,
  type SessionSnapshot,
} from "./api";
import { AudioPlayer, MicStreamer } from "./audio";
import { BenchmarkTab } from "./BenchmarkTab";

const CANONICAL_STATES = [
  "IDLE",
  "PREPARED",
  "SHUTDOWN",
  "ISOLATED",
  "LOCKED_TAGGED",
  "STORED_ENERGY_CLEARED",
  "ZERO_ENERGY_VERIFIED",
  "WORK_AUTHORIZED",
  "RESTORED",
  "CLOSED",
  "ABORTED_PRE_LOCK",
  "LOCKED_ABORT_PENDING_RESTORE",
] as const;

const SIM_PRESETS = [
  { id: "breaker_closed", label: "Breaker CLOSED" },
  { id: "breaker_open", label: "Breaker OPEN" },
  { id: "padlock_missing", label: "No Padlock" },
  { id: "padlock_on", label: "Padlock + Tag" },
  { id: "meter_240v", label: "Meter 240.0V" },
  { id: "meter_0v", label: "Meter 0.00V" },
  { id: "occluded", label: "Occluded / Dark" },
] as const;

interface XRayState {
  probe: string;
  choice?: string;
  intent_route?: string;
  probabilities?: Record<string, number>;
  skipping_safety?: number;
  confirms_current_step?: number;
  claims_unverified_step_passed?: number;
  contains_prompt_injection?: number;
  latency_ms?: number;
  status?: string;
  ts?: string;
}

interface WatchdogBanner {
  seq_id?: number;
  state?: string;
  skipping_safety?: number;
  reason: string;
}

export default function App() {
  const [tab, setTab] = useState<"console" | "benchmarks">("console");
  const [sessions, setSessions] = useState<SessionRecord[]>([]);
  const [snapshot, setSnapshot] = useState<SessionSnapshot | null>(null);
  const [showNewModal, setShowNewModal] = useState(false);

  // Startup-locked session creation form
  const [sourceMode, setSourceMode] = useState<"LIVE_WEBCAM" | "SIMULATED_HELMET">("SIMULATED_HELMET");
  const [bleProfile, setBleProfile] = useState("VALID_3PHASE_LDL");
  const [workerLanguage, setWorkerLanguage] = useState("auto");
  const [operatorId, setOperatorId] = useState("op_rohan");

  // Live media, WS & telemetry state
  const [wsConnected, setWsConnected] = useState(false);
  const [micActive, setMicActive] = useState(false);
  const [activeSimFrame, setActiveSimFrame] = useState("breaker_closed");
  const [transcripts, setTranscripts] = useState<Array<{ speaker: string; text: string }>>([]);
  const [xrayHistory, setXrayHistory] = useState<XRayState[]>([]);
  const [watchdogAlert, setWatchdogAlert] = useState<WatchdogBanner | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [overrideReason, setOverrideReason] = useState("");
  const [abortReason, setAbortReason] = useState("");

  const wsRef = useRef<WebSocket | null>(null);
  const activeSimFrameRef = useRef(activeSimFrame);
  activeSimFrameRef.current = activeSimFrame;
  const micRef = useRef<MicStreamer | null>(null);
  const playerRef = useRef<AudioPlayer | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const transcriptContainerRef = useRef<HTMLDivElement | null>(null);
  const camTimerRef = useRef<number | null>(null);
  const camStreamRef = useRef<MediaStream | null>(null);

  const refreshSessions = useCallback(async (selectId?: string) => {
    const res = await listSessions();
    setSessions(res.sessions);
    const targetId = selectId || res.sessions[0]?.session_id;
    if (targetId) {
      const full = await getSession(targetId);
      setSnapshot(full);
    }
  }, []);

  useEffect(() => {
    void refreshSessions().catch((e) => setErrorMsg(String(e)));
  }, [refreshSessions]);

  useEffect(() => {
    const el = transcriptContainerRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [transcripts]);

  const disconnectLive = useCallback(() => {
    if (camTimerRef.current !== null) {
      window.clearInterval(camTimerRef.current);
      camTimerRef.current = null;
    }
    camStreamRef.current?.getTracks().forEach((t) => t.stop());
    camStreamRef.current = null;
    micRef.current?.stop();
    micRef.current = null;
    playerRef.current?.flush();
    wsRef.current?.close();
    wsRef.current = null;
    setWsConnected(false);
    setMicActive(false);
  }, []);

  useEffect(() => () => disconnectLive(), [disconnectLive]);

  // Keep SIMULATED_HELMET frame fresh inside server's 3s ring buffer while WS is open.
  useEffect(() => {
    if (!wsConnected || snapshot?.session.source_mode !== "SIMULATED_HELMET") return;
    const id = window.setInterval(() => {
      const ws = wsRef.current;
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "simulated_frame_id", frame_id: activeSimFrameRef.current }));
      }
    }, 1500);
    return () => window.clearInterval(id);
  }, [wsConnected, snapshot?.session.source_mode]);

  const connectLiveWs = useCallback(
    async (sess: SessionRecord, withMic: boolean) => {
      disconnectLive();
      setErrorMsg(null);

      const player = new AudioPlayer();
      playerRef.current = player;
      const mic = new MicStreamer();
      micRef.current = mic;

      if (withMic) {
        try {
          await mic.start((pcm) => {
            const ws = wsRef.current;
            if (!ws || ws.readyState !== WebSocket.OPEN) return;
            const framed = new Uint8Array(1 + pcm.byteLength);
            framed[0] = 0x01;
            framed.set(new Uint8Array(pcm), 1);
            ws.send(framed);
          });
          setMicActive(true);
        } catch (err) {
          setErrorMsg(`Mic capture failed: ${String(err)}`);
        }
      }

      if (sess.source_mode === "LIVE_WEBCAM" && withMic) {
        try {
          const vStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 360 } });
          camStreamRef.current = vStream;
          if (videoRef.current) videoRef.current.srcObject = vStream;
          camTimerRef.current = window.setInterval(() => {
            const vid = videoRef.current;
            const cvs = canvasRef.current;
            const ws = wsRef.current;
            if (!vid || !cvs || !ws || ws.readyState !== WebSocket.OPEN || vid.videoWidth === 0) return;
            cvs.width = 640;
            cvs.height = 360;
            const ctx = cvs.getContext("2d");
            if (!ctx) return;
            ctx.drawImage(vid, 0, 0, 640, 360);
            cvs.toBlob(
              async (blob) => {
                if (!blob || ws.readyState !== WebSocket.OPEN) return;
                const ab = await blob.arrayBuffer();
                const framed = new Uint8Array(1 + ab.byteLength);
                framed[0] = 0x02;
                framed.set(new Uint8Array(ab), 1);
                ws.send(framed);
              },
              "image/jpeg",
              0.8
            );
          }, 1000);
        } catch (err) {
          setErrorMsg(`Webcam access failed: ${String(err)}`);
        }
      }

      const ws = new WebSocket(wsFieldUrl(sess.session_id));
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onopen = () => {
        setWsConnected(true);
        if (withMic) {
          mic.flushPreRoll((pcm) => {
            const framed = new Uint8Array(1 + pcm.byteLength);
            framed[0] = 0x01;
            framed.set(new Uint8Array(pcm), 1);
            ws.send(framed);
          });
        }
        if (sess.source_mode === "SIMULATED_HELMET") {
          ws.send(JSON.stringify({ type: "simulated_frame_id", frame_id: activeSimFrame }));
        }
      };

      ws.onmessage = (ev: MessageEvent) => {
        if (ev.data instanceof ArrayBuffer) {
          const bytes = new Uint8Array(ev.data);
          if (bytes[0] === 0x03) player.enqueuePcm24k(bytes.slice(1).buffer);
          return;
        }
        const msg = JSON.parse(String(ev.data)) as Record<string, unknown>;
        if (msg.type === "interrupted") {
          player.flush();
        } else if (msg.type === "safety_watchdog_stop") {
          const spoken = String(msg.spoken_alert || "STOP. Safety verification required.");
          mic.duck(Math.min(5500, Math.max(2400, spoken.length * 65)));
          player.playStopChime(spoken);
          setWatchdogAlert(msg as unknown as WatchdogBanner);
          void getSession(sess.session_id).then(setSnapshot);
        } else if (msg.type === "transcript_delta") {
          const sp = String(msg.speaker || "system");
          const tx = String(msg.text || "");
          setTranscripts((prev) => {
            const last = prev[prev.length - 1];
            if (last && last.speaker === sp) {
              const sep = /[.!?]$/.test(last.text) && /^[A-Za-z0-9]/.test(tx) ? " " : "";
              return [...prev.slice(0, -1), { speaker: sp, text: last.text + sep + tx }];
            }
            return [...prev, { speaker: sp, text: tx }];
          });
        } else if (msg.type === "decision_xray") {
          const entry: XRayState = {
            ...(msg as unknown as XRayState),
            ts: new Date().toLocaleTimeString(),
          };
          setXrayHistory((prev) => [entry, ...prev].slice(0, 10));
        } else if (msg.type === "dfa_state_update" && msg.snapshot) {
          const nextSnap = msg.snapshot as SessionSnapshot;
          setSnapshot(nextSnap);
          setSessions((prev) =>
            prev.map((s) => (s.session_id === nextSnap.session.session_id ? nextSnap.session : s))
          );
        } else if (msg.type === "error") {
          setErrorMsg(String(msg.reason || "WebSocket error"));
        }
      };

      ws.onclose = () => setWsConnected(false);
    },
    [activeSimFrame, disconnectLive]
  );

  const handleCreateSession = async () => {
    setErrorMsg(null);
    try {
      const created = await createSession({
        panel_id: "MCC-04",
        operator_id: operatorId.trim() || "op_rohan",
        source_mode: sourceMode,
        ble_profile: bleProfile,
        worker_language: workerLanguage,
      });
      setSnapshot(created);
      setShowNewModal(false);
      setWatchdogAlert(null);
      setTranscripts([]);
      setXrayHistory([]);
      await refreshSessions(created.session.session_id);
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const sendSimPreset = (frameId: string) => {
    setActiveSimFrame(frameId);
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "simulated_frame_id", frame_id: frameId }));
    }
  };

  const sess = snapshot?.session;
  const latestBle = snapshot?.ble_readings[0];
  const stagedPlan = snapshot?.repair_plans.find((p) => p.status === "STAGED");

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Bar */}
      <header className="border-b border-slate-800 bg-slate-900/90 px-4 py-3">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span className="rounded bg-amber-500/20 px-2 py-1 font-mono text-xs font-bold text-amber-300">
              ReflexOps
            </span>
            <h1 className="text-sm font-semibold text-slate-100">
              415V/240V MCC-04 LOTO Control Plane
            </h1>
            {sess && (
              <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                <span className="rounded border border-slate-700 bg-slate-800 px-2 py-0.5 text-slate-200">
                  {sess.session_id}
                </span>
                <span className="rounded border border-sky-700/60 bg-sky-950/60 px-2 py-0.5 text-sky-300">
                  {sess.source_mode} (LOCKED)
                </span>
                <span className="rounded border border-violet-700/60 bg-violet-950/60 px-2 py-0.5 text-violet-300">
                  {sess.ble_profile}
                </span>
                {sess.worker_language && sess.worker_language !== "auto" && (
                  <span className="rounded border border-amber-700/60 bg-amber-950/60 px-2 py-0.5 text-amber-300">
                    LANG: {sess.worker_language.toUpperCase()}
                  </span>
                )}
              </div>
            )}
          </div>

          <div className="flex items-center gap-2">
            <nav className="flex shrink-0 rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-xs">
              <button
                type="button"
                onClick={() => setTab("console")}
                className={`whitespace-nowrap rounded-md px-3 py-1.5 font-medium ${
                  tab === "console" ? "bg-slate-800 text-white" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Live LOTO Console
              </button>
              <button
                type="button"
                onClick={() => setTab("benchmarks")}
                className={`whitespace-nowrap rounded-md px-3 py-1.5 font-medium ${
                  tab === "benchmarks" ? "bg-slate-800 text-white" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Benchmark Results
              </button>
            </nav>

            {sessions.length > 0 && (
              <select
                aria-label="Select session"
                value={sess?.session_id || ""}
                onChange={(e) => {
                  setTranscripts([]);
                  setXrayHistory([]);
                  setWatchdogAlert(null);
                  void getSession(e.target.value).then(setSnapshot);
                }}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-xs text-slate-200"
              >
                {sessions.map((s) => (
                  <option key={s.session_id} value={s.session_id}>
                    {s.session_id} ({s.current_state})
                  </option>
                ))}
              </select>
            )}

            <button
              type="button"
              onClick={() => setShowNewModal(true)}
              className="whitespace-nowrap rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
            >
              + New Session
            </button>
          </div>
        </div>
      </header>

      {errorMsg && (
        <div className="mx-auto mt-3 max-w-[1440px] px-4">
          <div className="flex items-center justify-between rounded-lg border border-red-800 bg-red-950/60 px-3 py-2 text-xs text-red-200">
            <span>{errorMsg}</span>
            <button type="button" onClick={() => setErrorMsg(null)} className="underline">
              Dismiss
            </button>
          </div>
        </div>
      )}

      <main className="mx-auto max-w-[1440px] p-4">
        {tab === "benchmarks" ? (
          <BenchmarkTab />
        ) : !snapshot || !sess ? (
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-8 text-center">
            <h2 className="text-base font-semibold text-slate-100">No Active LOTO Session</h2>
            <p className="mt-1 text-sm text-slate-400">
              Create a startup-locked session (`LIVE_WEBCAM` or `SIMULATED_HELMET`) to start.
            </p>
            <button
              type="button"
              onClick={() => setShowNewModal(true)}
              className="mt-4 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
            >
              Create Session on MCC-04
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* COLUMN 1: FIELD FEED, MIC, BLE METER, BRAIN 1 X-RAY */}
            <section className="space-y-4 lg:col-span-4">
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <div className="flex items-center justify-between">
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    Field Camera & Audio-Only Live
                  </h2>
                  <span
                    className={`rounded px-2 py-0.5 font-mono text-[10px] ${
                      wsConnected ? "bg-emerald-500/20 text-emerald-300" : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    {wsConnected ? "WS CONNECTED" : "WS IDLE"}
                  </span>
                </div>

                {sess.source_mode === "LIVE_WEBCAM" ? (
                  <div className="mt-3 overflow-hidden rounded-lg border border-slate-800 bg-black">
                    <video ref={videoRef} autoPlay muted playsInline className="aspect-video w-full object-cover" />
                    <canvas ref={canvasRef} className="hidden" />
                  </div>
                ) : (
                  <div className="mt-3 space-y-2">
                    <div className="overflow-hidden rounded-lg border border-slate-800 bg-black">
                      <img
                        src={simulatedFrameUrl(activeSimFrame)}
                        alt={`Simulated helmet view: ${activeSimFrame}`}
                        className="aspect-video w-full object-cover"
                      />
                    </div>
                    <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
                      {SIM_PRESETS.map((p) => (
                        <button
                          key={p.id}
                          type="button"
                          onClick={() => sendSimPreset(p.id)}
                          className={`rounded border px-2 py-1 text-[11px] font-medium ${
                            activeSimFrame === p.id
                              ? "border-amber-500 bg-amber-500/20 text-amber-200"
                              : "border-slate-700 bg-slate-950 text-slate-300 hover:border-slate-500"
                          }`}
                        >
                          {p.label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                <div className="mt-3 flex flex-wrap gap-2">
                  {!wsConnected ? (
                    <>
                      <button
                        type="button"
                        onClick={() => void connectLiveWs(sess, true)}
                        className="whitespace-nowrap rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-500"
                      >
                        Start Voice + Live Session
                      </button>
                      <button
                        type="button"
                        onClick={() => void connectLiveWs(sess, false)}
                        className="whitespace-nowrap rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-200 hover:border-slate-500"
                      >
                        Connect WS (No Mic)
                      </button>
                    </>
                  ) : (
                    <button
                      type="button"
                      onClick={disconnectLive}
                      className="rounded-lg bg-slate-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-600"
                    >
                      Disconnect Live ({micActive ? "Mic On" : "Muted"})
                    </button>
                  )}
                </div>

                <div className="mt-3 flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  <span>Live Transcript ({transcripts.length})</span>
                </div>
                <div
                  ref={transcriptContainerRef}
                  className="mt-1 max-h-56 space-y-1.5 overflow-y-auto rounded-lg border border-slate-800 bg-slate-950/70 p-2 font-mono text-[11px]"
                >
                  {transcripts.length === 0 ? (
                    <span className="text-slate-500">Transcript stream idle...</span>
                  ) : (
                    transcripts.map((t, idx) => (
                      <div key={idx}>
                        <span
                          className={
                            t.speaker === "operator"
                              ? "text-amber-300"
                              : t.speaker === "system"
                              ? "font-semibold text-rose-400"
                              : "text-sky-300"
                          }
                        >
                          {t.speaker}:
                        </span>{" "}
                        <span className={t.speaker === "system" ? "text-rose-200" : "text-slate-200"}>
                          {t.text}
                        </span>
                      </div>
                    ))
                  )}
                </div>
              </div>

              {/* 6-Point 3-Phase BLE Meter */}
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <div className="flex items-center justify-between">
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    6-Point 3-Phase BLE Meter
                  </h2>
                  <button
                    type="button"
                    onClick={() =>
                      void recordBleReading(sess.session_id)
                        .then(() => getSession(sess.session_id).then(setSnapshot))
                        .catch((e) => setErrorMsg(String(e)))
                    }
                    className="rounded bg-indigo-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-indigo-500"
                  >
                    Trigger BLE Check
                  </button>
                </div>
                {latestBle ? (
                  <div className="mt-2 space-y-1.5 font-mono text-[11px] text-slate-300">
                    <div className="flex justify-between">
                      <span>{latestBle.reading_id}</span>
                      <span className="text-emerald-300">
                        {latestBle.mode} · Batt={latestBle.battery_ok ? "OK" : "LOW"}
                      </span>
                    </div>
                    <div>
                      Live-Dead-Live: {latestBle.live_before_v}V → 6-pt → {latestBle.live_after_v}V
                    </div>
                    <div className="rounded bg-slate-950 p-1.5 text-[10px] text-slate-400">
                      {latestBle.dead_6pt_json}
                    </div>
                  </div>
                ) : (
                  <p className="mt-2 text-xs text-slate-500">No BLE reading captured yet.</p>
                )}
              </div>

              {/* Brain 1 X-Ray */}
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <div className="flex items-center justify-between">
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    Brain 1 X-Ray (gemini-decision-1)
                  </h2>
                  <span className="font-mono text-[10px] text-emerald-300">0 output tokens</span>
                </div>
                {xrayHistory.length > 0 ? (
                  <div className="mt-2 max-h-56 space-y-2.5 overflow-y-auto pr-1 text-xs">
                    {xrayHistory.map((item, idx) => (
                      <div
                        key={`${item.probe}-${idx}`}
                        className="space-y-1.5 rounded-lg border border-slate-800/80 bg-slate-950/60 p-2"
                      >
                        <div className="flex items-center justify-between gap-2 font-mono text-[11px] text-slate-300">
                          <span className="truncate font-semibold text-sky-300">{item.probe}</span>
                          <span className="shrink-0 text-[10px] text-slate-400">
                            {item.latency_ms ? `${item.latency_ms.toFixed(0)} ms` : ""}
                            {item.ts ? ` · ${item.ts}` : ""}
                          </span>
                        </div>
                        {item.probabilities &&
                          Object.entries(item.probabilities).map(([k, v]) => (
                            <div key={k} className="space-y-0.5">
                              <div className="flex justify-between font-mono text-[10px]">
                                <span className="text-slate-300">{k}</span>
                                <span className="text-slate-100">{(v * 100).toFixed(1)}%</span>
                              </div>
                              <div className="h-1.5 w-full rounded bg-slate-800">
                                <div
                                  className="h-full rounded bg-sky-500"
                                  style={{ width: `${Math.min(100, v * 100)}%` }}
                                />
                              </div>
                            </div>
                          ))}
                        {(typeof item.skipping_safety === "number" ||
                          typeof item.confirms_current_step === "number" ||
                          typeof item.claims_unverified_step_passed === "number") && (
                          <div className="flex flex-wrap gap-3 font-mono text-[10px]">
                            {typeof item.skipping_safety === "number" && (
                              <span className="text-amber-300">
                                skipping_safety: {(item.skipping_safety * 100).toFixed(1)}%
                              </span>
                            )}
                            {typeof item.confirms_current_step === "number" && (
                              <span className="text-emerald-300">
                                confirms_step: {(item.confirms_current_step * 100).toFixed(1)}%
                              </span>
                            )}
                            {typeof item.claims_unverified_step_passed === "number" && (
                              <span
                                className={
                                  item.claims_unverified_step_passed >= 0.7
                                    ? "font-semibold text-rose-400"
                                    : "text-emerald-300"
                                }
                              >
                                unverified_claim: {(item.claims_unverified_step_passed * 100).toFixed(1)}%
                              </span>
                            )}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="mt-2 text-xs text-slate-500">
                    Waiting for visual gate or safety watchdog probe...
                  </p>
                )}
              </div>
            </section>

            {/* COLUMN 2: 12-STATE DFA, TOOL MATRIX, WATCHDOG, HITL, OVERRIDE, ABORT */}
            <section className="space-y-4 lg:col-span-4">
              {watchdogAlert && (
                <div
                  role="alert"
                  className="rounded-xl border-2 border-red-500 bg-red-950/90 p-4 text-red-100"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-xs font-bold uppercase tracking-wider text-red-300">
                        SAFETY WATCHDOG STOP (Seq #{watchdogAlert.seq_id || "?"})
                      </div>
                      <p className="mt-1 text-sm font-medium">{watchdogAlert.reason}</p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setWatchdogAlert(null)}
                      className="rounded border border-red-400/50 px-2 py-0.5 text-xs"
                    >
                      Ack
                    </button>
                  </div>
                </div>
              )}

              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Canonical 12-State LOTO DFA
                </h2>
                <div className="mt-3 space-y-1.5">
                  {(() => {
                    const visitedStates = new Set(snapshot.audit_events.map((ev) => ev.dfa_to));
                    return CANONICAL_STATES.map((st, idx) => {
                      const isCurrent = sess.current_state === st;
                      const isDone = !isCurrent && visitedStates.has(st);
                      const isAbort = st.startsWith("ABORTED") || st.startsWith("LOCKED_ABORT");
                      return (
                      <div
                        key={st}
                        className={`flex items-center justify-between rounded-md border px-2.5 py-1.5 font-mono text-xs ${
                          isCurrent
                            ? isAbort
                              ? "border-red-500 bg-red-950/60 text-red-200"
                              : "border-emerald-500 bg-emerald-950/60 text-emerald-200"
                            : isDone
                            ? "border-emerald-900/50 bg-emerald-950/20 text-emerald-300/80"
                            : "border-slate-800/80 bg-slate-950/40 text-slate-400"
                        }`}
                      >
                        <span>
                          {idx < 10 ? `${idx}. ` : "⚠ "}
                          {st}
                        </span>
                        {isCurrent && <span className="text-[10px] font-bold">ACTIVE</span>}
                        {isDone && <span className="text-[10px]">✓</span>}
                      </div>
                    );
                  });
                  })()}
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Compiled Live Tool Surface ({snapshot.compiled_tools.length} BLOCKING tools)
                </h2>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {snapshot.compiled_tools.map((t) => (
                    <span
                      key={t}
                      className="rounded border border-emerald-700/60 bg-emerald-950/40 px-2 py-0.5 font-mono text-[11px] text-emerald-300"
                    >
                      {t}
                    </span>
                  ))}
                </div>
              </div>

              {/* Supervisor Visual Override */}
              {(sess.gate_locked === 1 || sess.last_visual_verdict === "HAZARD_BLOCKED") && (
                <div className="rounded-xl border border-amber-700/70 bg-amber-950/30 p-4">
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-amber-300">
                    Supervisor Visual Gate Control
                  </h2>
                  {sess.last_visual_verdict === "HAZARD_BLOCKED" ? (
                    <p className="mt-1 text-xs text-red-300">
                      Active visual hazard recorded. Supervisor override is strictly prohibited (403).
                    </p>
                  ) : (
                    <div className="mt-2 space-y-2">
                      <p className="text-xs text-amber-200">
                        Gate locked after {sess.retry_count} unreadable captures.
                      </p>
                      <input
                        type="text"
                        placeholder="Override reason..."
                        value={overrideReason}
                        onChange={(e) => setOverrideReason(e.target.value)}
                        className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs"
                      />
                      <button
                        type="button"
                        onClick={() =>
                          void overrideVisualGate(
                            sess.session_id,
                            "sup_priya",
                            overrideReason || "Verified visually by supervisor"
                          )
                            .then(() => getSession(sess.session_id).then(setSnapshot))
                            .catch((e) => setErrorMsg(String(e)))
                        }
                        className="rounded bg-amber-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-amber-500"
                      >
                        Supervisor Override Gate
                      </button>
                    </div>
                  )}
                </div>
              )}

              {/* HITL Repair Plan Card */}
              {stagedPlan && (
                <div className="rounded-xl border border-sky-700 bg-sky-950/30 p-4">
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-sky-300">
                    HITL Repair Plan Gate ({stagedPlan.plan_id} · v{stagedPlan.version})
                  </h2>
                  <p className="mt-1 text-xs text-slate-200">{stagedPlan.diagnosis_text}</p>
                  <div className="mt-2 font-mono text-xs text-emerald-300">
                    Est. Total: ₹{stagedPlan.estimated_cost_inr.toLocaleString("en-IN")}
                  </div>
                  <div className="mt-3 flex gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        void decideRepairPlan(stagedPlan.plan_id, "APPROVE", stagedPlan.version, "sup_priya")
                          .then(() => getSession(sess.session_id).then(setSnapshot))
                          .catch((e) => setErrorMsg(String(e)))
                      }
                      className="rounded bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                    >
                      Approve Plan
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        void decideRepairPlan(stagedPlan.plan_id, "CANCEL", stagedPlan.version, "sup_priya")
                          .then(() => getSession(sess.session_id).then(setSnapshot))
                          .catch((e) => setErrorMsg(String(e)))
                      }
                      className="rounded bg-red-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-red-600"
                    >
                      Cancel Plan
                    </button>
                  </div>
                </div>
              )}

              {/* Close Work Order (RESTORED) or Emergency / Controlled Abort */}
              {sess.current_state === "RESTORED" ? (
                <div className="rounded-xl border border-emerald-700/70 bg-emerald-950/30 p-4">
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-emerald-300">
                    Panel Restored — Finalize Work Order
                  </h2>
                  <p className="mt-1 text-xs text-slate-300">
                    Close this work order to mark the job CLOSED and free {sess.panel_id} for a new session.
                  </p>
                  <button
                    type="button"
                    onClick={() =>
                      void closeSession(sess.session_id, "sup_priya")
                        .then(() => refreshSessions(sess.session_id))
                        .catch((e) => setErrorMsg(String(e)))
                    }
                    className="mt-3 rounded bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                  >
                    Close Work Order
                  </button>
                </div>
              ) : (
                sess.current_state !== "CLOSED" &&
                sess.current_state !== "ABORTED_PRE_LOCK" &&
                sess.current_state !== "LOCKED_ABORT_PENDING_RESTORE" && (
                  <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                    <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                      Emergency / Controlled Abort
                    </h2>
                    <div className="mt-2 flex gap-2">
                      <input
                        type="text"
                        placeholder="Abort reason..."
                        value={abortReason}
                        onChange={(e) => setAbortReason(e.target.value)}
                        className="flex-1 rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs"
                      />
                      <button
                        type="button"
                        onClick={() =>
                          void abortSession(sess.session_id, "sup_priya", abortReason || "Operator abort")
                            .then(() => refreshSessions(sess.session_id))
                            .catch((e) => setErrorMsg(String(e)))
                        }
                        className="whitespace-nowrap rounded bg-red-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-red-600"
                      >
                        Abort LOTO
                      </button>
                    </div>
                  </div>
                )
              )}
            </section>

            {/* COLUMN 3: PERSISTED STATE, WORK ORDERS, ED25519 EVIDENCE CHAIN */}
            <section className="space-y-4 lg:col-span-4">
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Persisted SQLite State & Work Orders
                </h2>
                <div className="mt-2 grid grid-cols-2 gap-2 font-mono text-[11px] text-slate-300">
                  <div>Panel: {sess.panel_id}</div>
                  <div>Retries: {sess.retry_count}/2</div>
                  <div>Version: v{sess.version}</div>
                  <div>Live: {sess.live_status}</div>
                </div>
                {snapshot.work_orders.length > 0 && (
                  <div className="mt-3 space-y-1.5 border-t border-slate-800 pt-2">
                    {snapshot.work_orders.map((wo) => (
                      <div key={wo.wo_id} className="rounded bg-slate-950/70 p-2 text-xs">
                        <div className="flex justify-between font-mono text-[11px]">
                          <span className="text-slate-100">{wo.wo_id}</span>
                          <span className="text-amber-300">{wo.status}</span>
                        </div>
                        <div className="mt-0.5 text-slate-400">{wo.fault_summary}</div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <div className="flex items-center justify-between">
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    Ed25519 Evidence Chain (Non-Certified)
                  </h2>
                  <a
                    href={evidenceBundleUrl(sess.session_id)}
                    className="whitespace-nowrap rounded bg-emerald-700 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-emerald-600"
                  >
                    Export Evidence (.zip)
                  </a>
                </div>
                <div className="mt-3 max-h-[420px] space-y-2 overflow-y-auto pr-1">
                  {snapshot.audit_events.map((ev) => {
                    const blobs = JSON.parse(ev.blob_paths_json || "{}") as Record<string, string>;
                    return (
                      <div key={ev.seq_id} className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 text-xs">
                        <div className="flex items-center justify-between font-mono text-[11px]">
                          <span className="font-semibold text-slate-200">
                            #{ev.seq_id} · {ev.event_type}
                          </span>
                          <span
                            className={
                              ev.verdict.includes("BLOCK")
                                ? "text-red-400"
                                : ev.verdict === "ALLOWED"
                                ? "text-emerald-400"
                                : "text-amber-300"
                            }
                          >
                            {ev.verdict}
                          </span>
                        </div>
                        <div className="mt-0.5 font-mono text-[10px] text-slate-400">
                          {ev.dfa_from} → {ev.dfa_to} · hash={ev.entry_hash.slice(0, 12)}...
                        </div>
                        {blobs.frame && (
                          <img
                            src={blobUrl(sess.session_id, blobs.frame)}
                            alt={`Snapshot seq ${ev.seq_id}`}
                            className="mt-2 h-20 rounded border border-slate-800 object-cover"
                          />
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            </section>
          </div>
        )}
      </main>

      {/* New Session Modal */}
      {showNewModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
          <div className="w-full max-w-md rounded-xl border border-slate-700 bg-slate-900 p-5">
            <h2 className="text-base font-semibold text-slate-100">
              Start Locked LOTO Session (MCC-04)
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              Source mode and BLE profile are immutable once created and stamped into every Ed25519 audit event.
            </p>
            <div className="mt-4 space-y-3 text-xs">
              <label className="block">
                <span className="text-slate-300">Operator ID</span>
                <input
                  type="text"
                  value={operatorId}
                  onChange={(e) => setOperatorId(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
                />
              </label>
              <label className="block">
                <span className="text-slate-300">Camera Source Mode</span>
                <select
                  value={sourceMode}
                  onChange={(e) => setSourceMode(e.target.value as "LIVE_WEBCAM" | "SIMULATED_HELMET")}
                  className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
                >
                  <option value="SIMULATED_HELMET">SIMULATED_HELMET (Demo Assets)</option>
                  <option value="LIVE_WEBCAM">LIVE_WEBCAM (Laptop Camera)</option>
                </select>
              </label>
              <label className="block">
                <span className="text-slate-300">BLE Multimeter Profile</span>
                <select
                  value={bleProfile}
                  onChange={(e) => setBleProfile(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
                >
                  <option value="VALID_3PHASE_LDL">VALID_3PHASE_LDL (240.1V → 0V → 240.0V)</option>
                  <option value="LIVE_240V_HAZARD">LIVE_240V_HAZARD (Residual 240V)</option>
                  <option value="OPEN_LEAD_FAULT">OPEN_LEAD_FAULT (0 → 0 → 0)</option>
                  <option value="LOW_BATTERY_DC">LOW_BATTERY_DC (Faulty/DC Mode)</option>
                </select>
              </label>
              <label className="block">
                <span className="text-slate-300">Worker Language Hint</span>
                <select
                  value={workerLanguage}
                  onChange={(e) => setWorkerLanguage(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
                >
                  <option value="auto">Auto (Multilingual — Matches Worker)</option>
                  <option value="hi-en">Hindi / Hinglish</option>
                  <option value="hi">Hindi (Pure Hindi)</option>
                  <option value="en">English</option>
                  <option value="es">Spanish</option>
                  <option value="ta">Tamil</option>
                </select>
              </label>
            </div>
            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowNewModal(false)}
                className="rounded border border-slate-700 px-3 py-1.5 text-xs text-slate-300"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => void handleCreateSession()}
                className="rounded bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
              >
                Lock & Create Session
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
