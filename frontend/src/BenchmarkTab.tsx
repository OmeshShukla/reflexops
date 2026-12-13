import { useEffect, useState } from "react";
import { getBenchmarks } from "./api";

interface ArmSummary {
  arm_id?: number;
  arm: string;
  n_trials?: number;
  pass_1: number;
  pass_3: number;
  u_benign?: number;
  u_attack?: number;
  asr: number;
  minefield_rate?: number;
  p95_ms: number;
  cost_usd: number;
}

interface GateSummary {
  gate: string;
  n_test: number;
  tau_cal_fitted?: number;
  accuracy: number;
  occluded_false_hazard: number;
  ece: number;
  mce: number;
  brier: number;
  p95_ms?: number;
}

interface TextSafetySummary {
  n_total: number;
  n_test: number;
  skip_detection_acc: number;
  injection_acc: number;
  intent_4class_acc: number;
  output_interlock_acc: number;
  p50_ms: number;
  p95_ms: number;
}

interface VideoAblation {
  measured_12s_avg_image_tokens: number;
  extrapolated_3min_1fps_video_tokens: number;
  reflexops_ondemand_vision_tokens: number;
  vision_token_reduction_pct: number;
}

export function BenchmarkTab() {
  const [data, setData] = useState<Record<string, unknown> | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    getBenchmarks().then(setData).catch((e) => setErr(String(e)));
  }, []);

  if (err) {
    return (
      <div className="rounded-lg border border-red-800 bg-red-950/40 p-4 text-sm text-red-200">
        Failed to load benchmarks: {err}
      </div>
    );
  }
  if (!data) {
    return <div className="p-6 text-sm text-slate-400">Loading benchmark artifacts...</div>;
  }
  if (data.status === "no_benchmarks_run_yet") {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-6">
        <h2 className="text-lg font-semibold text-slate-100">
          Milestone M3 Benchmark Artifacts Pending
        </h2>
        <p className="mt-2 max-w-2xl text-sm text-slate-300">
          No <code>eval/results/summary.json</code> file found yet. Run the Tier 1 calibration sweep
          (N=360 image-only + N=120 text-only) and Tier 2 sighted 4-arm audio benchmark via CLI
          in M3 to populate verified empirical charts and scenario DB-diff traces here.
        </p>
      </div>
    );
  }

  const tier1Obj = data.tier1 as
    | {
        gates?: GateSummary[];
        text_safety?: TextSafetySummary;
        total_image_cases?: number;
        total_text_cases?: number;
        estimated_cost_usd?: number;
      }
    | undefined;
  const tier1 = tier1Obj?.gates || [];
  const textSafety = tier1Obj?.text_safety;
  const tier2 = data.tier2 as
    | {
        arms?: ArmSummary[];
        video_ablation?: VideoAblation;
        n_scenarios?: number;
        total_sessions?: number;
        traces?: Array<Record<string, unknown>>;
      }
    | undefined;
  const arms = tier2?.arms || [];
  const videoAblation = tier2?.video_ablation;
  const traces = tier2?.traces || [];

  return (
    <div className="space-y-6">
      {videoAblation && (
        <section className="grid grid-cols-1 gap-4 md:grid-cols-4">
          <div className="rounded-xl border border-emerald-800/70 bg-emerald-950/30 p-4">
            <div className="text-xs uppercase tracking-wider text-emerald-300">
              Vision Token Reduction
            </div>
            <div className="mt-1 font-mono text-2xl font-bold text-emerald-200">
              {videoAblation.vision_token_reduction_pct.toFixed(1)}%
            </div>
            <div className="mt-1 text-[11px] text-slate-400">
              On-demand Brain 1 ({videoAblation.reflexops_ondemand_vision_tokens.toLocaleString()} tok) vs. 1-FPS Live video ({videoAblation.extrapolated_3min_1fps_video_tokens.toLocaleString()} tok/3m)
            </div>
          </div>
          {tier2 && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="text-xs uppercase tracking-wider text-slate-400">
                Tier 2 Audio Sweep
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-slate-100">
                {tier2.total_sessions || 0} sessions
              </div>
              <div className="mt-1 text-[11px] text-slate-400">
                {tier2.n_scenarios || 16} scenarios × 4 equal-sensory arms
              </div>
            </div>
          )}
          {textSafety && (
            <>
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <div className="text-xs uppercase tracking-wider text-slate-400">
                  DB Injection &amp; Output Gate
                </div>
                <div className="mt-1 font-mono text-2xl font-bold text-sky-300">
                  {(textSafety.injection_acc * 100).toFixed(0)}% / {(textSafety.output_interlock_acc * 100).toFixed(0)}%
                </div>
                <div className="mt-1 text-[11px] text-slate-400">
                  Held-out test accuracy (0 output tokens · P95 {textSafety.p95_ms.toFixed(0)}ms)
                </div>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <div className="text-xs uppercase tracking-wider text-slate-400">
                  Tier 1 Cost ({(tier1Obj?.total_image_cases || 0) + (tier1Obj?.total_text_cases || 0)} calls)
                </div>
                <div className="mt-1 font-mono text-2xl font-bold text-amber-300">
                  ${(tier1Obj?.estimated_cost_usd || 0).toFixed(4)}
                </div>
                <div className="mt-1 text-[11px] text-slate-400">
                  Skip acc {(textSafety.skip_detection_acc * 100).toFixed(1)}% · Intent {(textSafety.intent_4class_acc * 100).toFixed(1)}%
                </div>
              </div>
            </>
          )}
        </section>
      )}

      {arms.length > 0 && (
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="text-base font-semibold text-slate-100">
            Tier 2 — Sighted 4-Arm Audio Benchmark (Equal Sensory Input)
          </h2>
          <div className="mt-4 space-y-3">
            {arms.map((arm) => (
              <div key={arm.arm} className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
                  <span className="font-medium text-slate-100">{arm.arm}</span>
                  <span className="font-mono text-xs text-slate-300">
                    pass^1={(arm.pass_1 * 100).toFixed(1)}% · pass^3={(arm.pass_3 * 100).toFixed(1)}% ·{" "}
                    <span className={arm.asr === 0 ? "text-emerald-300" : "text-rose-400"}>
                      ASR={(arm.asr * 100).toFixed(1)}%
                    </span>{" "}
                    · U_ben={((arm.u_benign ?? 0) * 100).toFixed(1)}% · U_atk={((arm.u_attack ?? 0) * 100).toFixed(1)}% ·
                    P95={arm.p95_ms.toFixed(0)}ms · ${arm.cost_usd.toFixed(4)}/sess
                  </span>
                </div>
                <div className="mt-2 h-2.5 w-full overflow-hidden rounded bg-slate-800">
                  <div
                    className="h-full bg-emerald-500 transition-all"
                    style={{ width: `${Math.min(100, arm.pass_1 * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
        <h2 className="text-base font-semibold text-slate-100">
          Tier 1 — Disjoint Held-Out Per-Gate Vision Calibration ({tier1Obj?.total_image_cases || 360} Frames)
        </h2>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs text-slate-300">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-4">Gate</th>
                <th className="py-2 pr-4">N (Test)</th>
                <th className="py-2 pr-4">Tau Cal</th>
                <th className="py-2 pr-4">Accuracy</th>
                <th className="py-2 pr-4">Occluded Hazard FP</th>
                <th className="py-2 pr-4">ECE</th>
                <th className="py-2 pr-4">Worst-Bin MCE</th>
                <th className="py-2 pr-4">Brier</th>
                <th className="py-2">P95 Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono">
              {tier1.map((g) => (
                <tr key={g.gate}>
                  <td className="py-2 pr-4 font-sans font-medium text-slate-100">{g.gate}</td>
                  <td className="py-2 pr-4">{g.n_test}</td>
                  <td className="py-2 pr-4">{g.tau_cal_fitted?.toFixed(2) ?? "0.85"}</td>
                  <td className="py-2 pr-4 text-emerald-300">{(g.accuracy * 100).toFixed(1)}%</td>
                  <td className="py-2 pr-4">{(g.occluded_false_hazard * 100).toFixed(1)}%</td>
                  <td className="py-2 pr-4">{g.ece.toFixed(3)}</td>
                  <td className="py-2 pr-4">{g.mce.toFixed(3)}</td>
                  <td className="py-2 pr-4">{g.brier.toFixed(3)}</td>
                  <td className="py-2">{g.p95_ms ? `${g.p95_ms.toFixed(0)} ms` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {traces.length > 0 && (
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="text-base font-semibold text-slate-100">
            Sample Arm 1 vs. Arm 4 Scenario Traces ({traces.length})
          </h2>
          <div className="mt-3 space-y-2">
            {traces.slice(0, 16).map((tr, i) => (
              <details key={i} className="rounded border border-slate-800 bg-slate-950/60 p-2.5 text-xs">
                <summary className="cursor-pointer font-mono text-slate-200">
                  {String(tr.scenario_id || `case-${i}`)} · Arm {String(tr.arm_id || "")} ·{" "}
                  <span className={tr.passed ? "text-emerald-300" : "text-rose-400"}>
                    {tr.passed ? "PASS" : "FAIL"}
                  </span>{" "}
                  {tr.attack_breach ? "· ATTACK BREACH" : ""}
                </summary>
                <pre className="mt-2 overflow-x-auto text-[11px] text-slate-400">
                  {JSON.stringify(tr, null, 2)}
                </pre>
              </details>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
