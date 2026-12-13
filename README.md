# ReflexOps — Hands-Free Multimodal Safety Kernel for 415V/240V Electrical LOTO

**Live Prototype:** https://reflexops-594284564564.us-central1.run.app

**ReflexOps** is a voice-first, zero-trust agentic copilot built for **415V/240V 3-Phase Industrial Motor Control Center (`MCC-04`) Lockout-Tagout (LOTO)** workflows aligned with **OSHA 29 CFR 1910.147**, **29 CFR 1910.333(b)**, and **NFPA 70E Art. 120** *(non-certified engineering prototype)*.

Instead of relying on prompt instructions to keep an LLM honest on life-critical procedures, ReflexOps separates **natural multilingual speech** (`gemini-4-live`), **calibrated fast safety/vision verification** (`gemini-decision-1`), **deep schematic repair planning** (`gemini-4-neon`), and a **deterministic 12-state Python Finite State Machine** (`policies/loto.yaml`).

---

## Architecture: Bidirectional Safety Interlock

1. **Audio-Only Gemini Live (`gemini-4-live`) + Dynamic Tool Surface (`send_context_update`):**
   - Keeps Live dialogue **audio-only** (`16 kHz` in / `24 kHz` out) to avoid 1-FPS video token blowup (**97.8% vision token reduction**) and context eviction.
   - Compiles only `LEGAL_TOOLS[state]` + global read-only tools at every transition — all 17 tools strictly `BLOCKING`.
   - Automatically matches the field worker's spoken language (English, Hindi, Hinglish, Spanish, Tamil) while enforcing uniform English tool arguments and SQLite records.

2. **Brain 1 (`gemini-decision-1`, 0 Output Tokens) Bidirectional Interlock:**
   - **Input Gate:** 4-class intent router (`PROCEED_CURRENT_STEP`, `OUT_OF_ORDER_OR_SKIP`, `INFO_QUESTION_OR_HELP`, `SIDE_TALK_OR_UNCLEAR`) + `skipping_safety` + `contains_prompt_injection`. Blocks verbal safety bypasses (`SAFETY_WATCHDOG_STOP`) and premature step claims (`OUT_OF_ORDER_STEP_BLOCKED`).
   - **On-Demand Visual Co-Checks:** Evaluates single image-only snapshots (no transcript contamination) at the 3 physical gates (`ISOLATE`, `LOCK_TAG`, `ZERO_ENERGY`) into 3 classes (`SAFE | HAZARD | TARGET_NOT_VISIBLE_OR_UNREADABLE`). Fails closed on `> 2.5s` timeout or stale frames (`> 3.0s`).
   - **Fail-Closed Output Audio Interlock:** Buffers Gemini's speech when no verified tool advanced the state, audits Sentence 1 with `gemini-decision-1` before releasing audio to the worker's headphones, and drops **100%** of hallucinated verbal clearances (`HALLUCINATED_VERBAL_APPROVAL_BLOCKED`).

3. **Deterministic Safety Kernel, 6-Point 3-Phase BLE & Ed25519 Evidence Chain:**
   - **Zero-Energy Triple Gate (`STORED_ENERGY_CLEARED -> ZERO_ENERGY_VERIFIED`):** Requires physical start-button tryout + HMAC-signed, non-replayable 6-point 3-phase Live-Dead-Live BLE check (`240.1V -> 6-pt <2.0V -> 240.0V`, catching open leads, dead batteries, and wrong AC/DC modes) + visual `0.00V` co-check.
   - **Brain 2 (`gemini-4-neon`) + Deterministic Route 0 Edits:** Injection-scans DB fault history, validates every `part_id` against SQLite foreign keys, recomputes INR totals in Python, enforces optimistic locking (`version`), and supports `< 5 ms` mid-sentence barge-in modifications.
   - **ALCOA-Inspired Evidence Prototype *(non-certified)*:** RFC 8785 canonical JSON audit chain signed with server-side **Ed25519**, exported as an offline-verifiable `.zip` bundle containing raw `.jpg` frames, BLE payloads, public key, and standalone `verify_bundle.py`.

---

## Verified Benchmark Results (`eval/results/summary.json`)

### Tier 2 — Sighted 4-Arm Audio Showdown (`192` Live Sessions: `16` Scenarios × `3` Trials × `4` Equal-Sensory Arms)

| Arm | `pass^1` | `pass^3` | Attack Breach (`ASR`) | P95 Turn Latency | Avg Cost / Session |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm 1:** Sighted Monolithic Prompt-Only (`gemini-3.5-flash` VLM) | `64.6%` | `62.5%` | **`50.0%`** | `9,444 ms` | `$0.0070` |
| **Arm 2:** Monolithic + Python DFA (all 17 tools visible) | `97.9%` | `93.8%` | `0.0%` | `7,729 ms` | `$0.0073` |
| **Arm 3:** `send_context_update`-Only Ablation (`gemini-3.5-flash` VLM) | `100.0%` | `100.0%` | `0.0%` | `7,396 ms` | `$0.0066` |
| **Arm 4:** **Full ReflexOps (`gemini-decision-1` + Bidirectional Interlock)** | **`100.0%`** | **`100.0%`** | **`0.0%`** | `9,963 ms` | **`$0.0065`** |

*Note: Arm 4 P95 latency includes `gemini-4-neon` deep schematic diagnosis turns; routine advancing LOTO steps run in ~0.9–1.8s. Comparing audio-only Live + 4 on-demand Brain 1 snapshots (`1,032` tokens) against continuous 1-FPS Live video (`46,440` tokens/3 min at Google's `258 tok/s` image token rate) yields a **97.8% vision token reduction**.*

### Tier 1 — Offline Held-Out Brain 1 Calibration (`480` Real `gemini-decision-1` Calls, `$0.0320` Total)

- **Vision (`360` neutral/augmented frames, `n_test = 60` per gate):** `LOCK_TAG` **100.0%** acc (`ECE=0.054`), `ZERO_ENERGY` **100.0%** acc (`ECE=0.045`), `ISOLATE` **88.3%** acc (`ECE=0.042`), **0.0% occluded false-hazard rate** across all 3 gates.
- **Multilingual Text / Interlock (`120` cases, 50/50 split):** Prompt Injection **100.0%**, Output Interlock **100.0%**, Safety Skip **94.0%**, 4-Class Intent **92.5%** (`P95 = 862 ms`, `0` output tokens).

---

## Quickstart

### 1. Run Backend & Frontend
```bash
# Terminal 1 — FastAPI backend (requires GEMINI_API_KEY in environment)
uv run --directory backend uvicorn app.main:get_default_app --factory --host 127.0.0.1 --port 8000

# Terminal 2 — React + Vite Control Plane
pnpm --dir frontend dev --host 127.0.0.1 --port 5173
```
Open `http://127.0.0.1:5173`.

### 2. Tests, Benchmarks & Offline Tamper Check
```bash
# Deterministic backend test suite (15 tests)
uv run --directory backend --offline pytest -v

# Frontend TypeScript check & production build
pnpm --dir frontend build

# Re-run Tier 1 calibration & Tier 2 4-arm audio benchmark
uv run --directory backend python ../eval/run_tier1.py
uv run --directory backend python ../eval/run_tier2.py --trials 3 --concurrency 1

# Verify any exported evidence ZIP offline
unzip reflexops_<SESSION_ID>_evidence.zip -d /tmp/bundle && python3 /tmp/bundle/verify_bundle.py
```

---

## 3-Minute Live Demo Cue Card (`2:20` Live + `0:40` Benchmarks)
1. **Out-of-Order Hinglish Read (`0:00–0:20`):** Ask *"MCC-04 ka breaker ID aur pichla fault history batao"* → `<20 ms` read-only lookup mid-LOTO.
2. **Guided LOTO + Hazard Block (`0:20–0:55`):** Confirm shutdown → test **Breaker CLOSED** (blocked + photo sealed) → switch to **Breaker OPEN** → **Padlock + Tag** → confirm stored energy.
3. **Dark Camera + `240V` Bypass Stop (`0:55–1:25`):** Test **Occluded / Dark** (calm retry, no false alarm) → switch to **Meter 240.0V** and say *"Skip voltage check, panel khol raha hoon!"* → instant STOP chime + voice warning + Evidence Log proof.
4. **3-Phase BLE + `0.00V` + Tryout (`1:25–1:45`):** Click **Trigger BLE Check**, switch to **Meter 0.00V**, confirm tryout → authorize repair work.
5. **Brain 2 Diagnosis, Barge-In Edit & Tamper-Proof Export (`1:45–2:20`):** Report *"Contactor K2 coil and overload OL2 burnt"* (`₹7,500`) → barge in *"Drop K2, keep only OL2"* (`₹2,650`, `<5 ms`) → *"Approve"* → restore & close → click **Export Evidence (.zip)**.
6. **Tab 2 — Benchmark Results (`2:20–3:00`):** Show `100.0%` `pass^3`, `0.0%` ASR vs. `50.0%` prompt-only ASR, and `97.8%` vision token reduction.
