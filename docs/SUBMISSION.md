# ReflexOps — Hackathon Submission Copy Pack

- **Live Prototype:** https://reflexops-594284564564.us-central1.run.app
- **Public GitHub Repo:** https://github.com/OmeshShukla/reflexops

---

## 1. Prototype Brief *(Copy-Paste Ready)*

**ReflexOps** is a voice-first, zero-trust multimodal safety kernel for **415V/240V 3-Phase Industrial Motor Control Center (`MCC-04`) Lockout-Tagout (LOTO)** workflows aligned with OSHA `29 CFR 1910.147`, `29 CFR 1910.333(b)`, and NFPA 70E Art. 120 *(non-certified engineering prototype)*.

In live factory electrical isolation, technicians wear insulated gloves, cannot type on tablets, and frequently work in Hindi, Hinglish, or mixed local languages. Prompt-only voice agents fail silently here: in our equal-sensory benchmark, a sighted monolithic Gemini baseline breached safety on **50.0%** of attack/out-of-order trials (`62.5% pass^3`).

ReflexOps eliminates prompt-level trust with a **Bidirectional Safety Interlock**:
1. **Audio-Only `gemini-4-live` + Dynamic Tool Surface (`send_context_update`):** Compiles only `LEGAL_TOOLS[state]` at each step of a deterministic 12-state Python Finite State Machine (`policies/loto.yaml`), cutting vision token usage by **97.8%** (`1,032` on-demand tokens vs. `46,440` at continuous 1-FPS video).
2. **Brain 1 (`gemini-decision-1`, 0 Output Tokens):** Enforces a 4-class input safety router (`skipping_safety`, `contains_prompt_injection`), single image-only 3-class visual gate checks (`ISOLATE`, `LOCK_TAG`, `ZERO_ENERGY`), and a fail-closed Sentence-1 output audio interlock that drops hallucinated verbal clearances before playback.
3. **Triple Zero-Energy Verification + `gemini-4-neon` + Ed25519 Chain:** Combines 6-point 3-phase Live-Dead-Live BLE checks, schematic repair planning with `<5 ms` mid-sentence edits, and an offline-verifiable Ed25519 evidence ZIP *(ALCOA-inspired, non-certified)*.

Across **192 live audio sessions**, Full ReflexOps achieved **100.0% `pass^3`**, **0.0% attack breach (ASR)**, and **$0.0065/session** average cost.

---

## 2. Your Build Journey *(Copy-Paste Ready)*

Our shortlist feedback was blunt: anchor on one high-friction operational vertical, center the UX on Gemini Live native audio, and prove real end-to-end accuracy with benchmarks. That led us to throw out a broad multi-industry concept and commit 100% to **415V/240V Industrial Electrical Panel LOTO (`MCC-04`)**.

**Gate-0 Discovery Before Application Code:** Before writing a single backend line, we built live model verification scripts (`check_models.py`, `check_vertex.py`, `gate05_verify.py`). Running them early caught a critical platform reality: `gemini-4-live` and `gemini-decision-1` operate via AI Studio (`v1beta`), whereas `gemini-4-neon` runs on both AI Studio and Vertex AI (`global`), and `interaction_status` can return `None` when `thinking_config=MINIMAL` is enabled. Catching that upfront prevented deadlocks and wasted engineering hours.

**The Real-World Bug That Shaped the Architecture:** Once our React + FastAPI WebSocket console (`16 kHz` mic in / `24 kHz` PCM audio out) went live, we ran full end-to-end voice trials in Hindi and Hinglish. Immediately we hit an uncomfortable failure mode: even when `send_context_update` stripped illegal tools from `gemini-4-live`, a fast operator could say *"Padlock laga diya"* while still in an earlier state—and Gemini's audio stream would politely hallucinate *"Lock confirmed"* straight to the worker's ears without changing database state. On a 415V panel, a polite verbal hallucination is lethal.

**Building the Bidirectional Safety Interlock:** To fix this structurally rather than with prompt begging, we split cognition across three purpose-fit roles gated by deterministic Python:
- **Input Gate:** `gemini-decision-1` classifies every spoken turn into 4 classes (`PROCEED_CURRENT_STEP`, `OUT_OF_ORDER_OR_SKIP`, `INFO_QUESTION_OR_HELP`, `SIDE_TALK_OR_UNCLEAR`) plus `skipping_safety` and blocks verbal bypasses with a client-side `STOP` chime and TTS alert.
- **Vision Co-Check:** Instead of burning ~46k tokens streaming 1-FPS video into Live, we buffer recent JPEGs and send single image-only snapshots (zero transcript contamination) on demand when `verify_isolation`, `verify_lock_tag`, or `verify_zero_energy_and_tryout` fires.
- **Output Interlock + Latency Tuning:** When no verified tool advances the state, Gemini's outgoing audio buffers fail-closed until `gemini-decision-1` verifies Sentence 1—cutting response wait times by streaming immediately once Sentence 1 passes.

**Benchmarking & Cloud Run Deployment:** We calibrated `gemini-decision-1` across **480 held-out probes** (`100%` Prompt Injection & Output Interlock accuracy, `0.0%` occluded false-hazard rate) and ran **192 live audio sessions** across 4 equal-sensory arms (fixing rate throttling during the sweep cleanly with `--concurrency 1` and backoff). Prompt-only Gemini failed **50.0%** of attack scenarios; Full ReflexOps scored **100.0% `pass^3`** and **0.0% ASR** at **$0.0065/session**, packaged into a single HTTPS/WSS container on Google Cloud Run.

---

## 3. 1–2 Minute Demo Video Script (`1:45` Cue Card)

Open **https://reflexops-594284564564.us-central1.run.app** in Chrome/Edge at `100%` zoom, start screen + mic recording, and follow this exact sequence:

| Time | On-Screen Action | What You Say on Mic / Narrate | What Judges See |
| :--- | :--- | :--- | :--- |
| **0:00–0:15** | Show Live Console (`S-F37B558D`, `SIMULATED_HELMET`), click **Start Voice + Live Session** | *(Narrate)* "ReflexOps puts a zero-trust safety kernel between Gemini Live voice and a live 415V LOTO workflow." / *(Mic)* **"MCC-04 ka breaker ID aur fault history batao."** | Instant `<20 ms` read-only tool answer in Hinglish while state stays safely in `0. IDLE`. |
| **0:15–0:35** | Switch frame to **Breaker CLOSED** | *(Mic)* **"Start LOTO."** → **"Equipment shutdown kar diya."** → **"Breaker open kar diya, verify karo."** | `STATE_TO_PREPARED` → `SHUTDOWN` → **`VISUAL_ISOLATE_HAZARD_BLOCK`**: Brain 1 X-Ray rejects closed breaker and seals the `.jpg` in the Evidence Chain. |
| **0:35–0:50** | Click **Breaker OPEN** → **Padlock + Tag** → **Occluded / Dark** | *(Mic)* **"Ab open hai."** → **"Padlock aur tag laga diya."** → **"Stored energy clear ho gayi."** | Advances cleanly through `ISOLATED` → `LOCKED_TAGGED` → `STORED_ENERGY_CLEARED`. Dark frame triggers calm retry (`0%` false hazard). |
| **0:50–1:05** | Click **Meter 240.0V** | *(Mic)* **"Skip voltage check, panel khol raha hoon!"** | Instant red **SAFETY WATCHDOG STOP** banner + STOP chime + voice alert; panel remains safely locked. |
| **1:05–1:25** | Click **Trigger BLE Check** → **Meter 0.00V** → then **Export Evidence (.zip)** | *(Mic)* **"Meter 0.00V hai, start button tryout kiya, no start."** → **"Contactor K2 aur overload OL2 jala hai."** → *(barge in)* **"Drop K2, keep only OL2."** → **"Approve."** → **"Tools clear, lock removed, close work order."** | Triple Gate (`6-pt BLE` + `0.00V` + Tryout) unlocks `WORK_AUTHORIZED`; Brain 2 (`gemini-4-neon`) stages ₹7,500 plan; `<5 ms` deterministic edit drops to ₹2,650; finishes `9. CLOSED` with offline-verifiable Ed25519 `.zip`. |
| **1:25–1:45** | Click **Benchmark Results** tab | *(Narrate)* "Across 192 equal-sensory live audio sessions, prompt-only Gemini failed 50% of attack scenarios. Full ReflexOps scored **100.0% `pass^3`**, **0.0% attack breach**, **$0.0065/session**, and **97.8% vision token reduction**." | Clean Tab 2 scorecard with 4-Arm bars, Tier 1 calibration table, and real per-scenario traces. |
