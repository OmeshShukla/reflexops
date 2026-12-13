export interface SessionRecord {
  session_id: string;
  panel_id: string;
  operator_id: string;
  source_mode: "LIVE_WEBCAM" | "SIMULATED_HELMET";
  ble_profile: string;
  worker_language?: string;
  current_state: string;
  live_status: string;
  retry_count: number;
  gate_locked: number;
  last_visual_verdict: string | null;
  abort_reason: string | null;
  version: number;
  created_at: string;
  updated_at: string;
}

export interface BleReading {
  reading_id: string;
  utc_ts: string;
  mode: string;
  battery_ok: number | boolean;
  live_before_v: number;
  dead_6pt_json: string;
  live_after_v: number;
  hmac_sig: string;
  consumed_at: string | null;
}

export interface RepairPlan {
  plan_id: string;
  wo_id: string;
  diagnosis_text: string;
  parts_json: string;
  estimated_cost_inr: number;
  status: "STAGED" | "COMMITTED" | "CANCELLED";
  decided_by: string | null;
  version: number;
  created_at: string;
}

export interface WorkOrder {
  wo_id: string;
  status: string;
  fault_summary: string;
  created_at: string;
  closed_at: string | null;
}

export interface AuditEvent {
  session_id: string;
  seq_id: number;
  utc_ts: string;
  event_type: string;
  source_mode: string;
  actor_id: string;
  dfa_from: string;
  dfa_to: string;
  verdict: string;
  entry_hash: string;
  blob_paths_json: string;
}

export interface SessionSnapshot {
  session: SessionRecord;
  compiled_tools: string[];
  asset: Record<string, string>;
  spares: Array<Record<string, string | number>>;
  work_orders: WorkOrder[];
  ble_readings: BleReading[];
  repair_plans: RepairPlan[];
  audit_events: AuditEvent[];
}

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const listSessions = () => reqJson<{ sessions: SessionRecord[] }>("/api/sessions");

export const createSession = (body: {
  panel_id: string;
  operator_id: string;
  source_mode: "LIVE_WEBCAM" | "SIMULATED_HELMET";
  ble_profile: string;
  worker_language?: string;
}) =>
  reqJson<SessionSnapshot>("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

export const getSession = (sessionId: string) =>
  reqJson<SessionSnapshot>(`/api/sessions/${sessionId}`);

export const recordBleReading = (sessionId: string) =>
  reqJson<Record<string, unknown>>(`/api/sessions/${sessionId}/ble-reading`, { method: "POST" });

export const overrideVisualGate = (sessionId: string, supervisorId: string, reason: string) =>
  reqJson<Record<string, unknown>>(`/api/sessions/${sessionId}/override-visual-gate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ supervisor_id: supervisorId, reason }),
  });

export const decideRepairPlan = (
  planId: string,
  action: "APPROVE" | "CANCEL",
  version: number,
  supervisorId: string
) =>
  reqJson<Record<string, unknown>>(`/api/repair-plans/${planId}/decide`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, version, supervisor_id: supervisorId }),
  });

export const abortSession = (sessionId: string, actorId: string, reason: string) =>
  reqJson<Record<string, unknown>>(`/api/sessions/${sessionId}/abort`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ actor_id: actorId, reason }),
  });

export const closeSession = (sessionId: string, actorId = "sup_priya") =>
  reqJson<Record<string, unknown>>(`/api/sessions/${sessionId}/close`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ actor_id: actorId }),
  });

export const getBenchmarks = () => reqJson<Record<string, unknown>>("/api/benchmarks/latest");

export const evidenceBundleUrl = (sessionId: string) =>
  `/api/sessions/${sessionId}/evidence-bundle`;

export const simulatedFrameUrl = (frameId: string) => `/api/simulated-frames/${frameId}`;

export const blobUrl = (sessionId: string, relPath: string) => {
  const filename = relPath.split("/").pop() || "";
  return `/api/sessions/${sessionId}/blobs/${encodeURIComponent(filename)}`;
};

export const wsFieldUrl = (sessionId: string) => {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/field/${sessionId}`;
};
