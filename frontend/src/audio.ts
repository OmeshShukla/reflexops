/**
 * Browser WebAudio helpers:
 * - MicStreamer: 16 kHz Int16 PCM capture via inline AudioWorklet with echoCancellation:true,
 *   2-second pre-roll buffer for reconnects, and duck(ms) during STOP alarms.
 * - AudioPlayer: 24 kHz Int16 PCM playback with <20ms flush() and synthesized STOP chime.
 */

const WORKLET_CODE = `
class Pcm16kProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._acc = [];
    this._ratio = sampleRate / 16000;
  }
  process(inputs) {
    const input = inputs[0]?.[0];
    if (!input || input.length === 0) return true;
    for (let i = 0; i < input.length; i += this._ratio) {
      const idx = Math.floor(i);
      const s = Math.max(-1, Math.min(1, input[idx]));
      this._acc.push(s < 0 ? s * 0x8000 : s * 0x7fff);
    }
    if (this._acc.length >= 1600) {
      const pcm = new Int16Array(this._acc.splice(0, 1600));
      this.port.postMessage(pcm.buffer, [pcm.buffer]);
    }
    return true;
  }
}
registerProcessor("pcm-16k-processor", Pcm16kProcessor);
`;

export class MicStreamer {
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private worklet: AudioWorkletNode | null = null;
  private preRoll: ArrayBuffer[] = [];
  private duckUntil = 0;
  private onChunk: ((pcm: ArrayBuffer) => void) | null = null;

  async start(onChunk: (pcm: ArrayBuffer) => void): Promise<void> {
    this.onChunk = onChunk;
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    });
    this.ctx = new AudioContext();
    const blobUrl = URL.createObjectURL(
      new Blob([WORKLET_CODE], { type: "application/javascript" })
    );
    try {
      await this.ctx.audioWorklet.addModule(blobUrl);
    } finally {
      URL.revokeObjectURL(blobUrl);
    }
    const source = this.ctx.createMediaStreamSource(this.stream);
    this.worklet = new AudioWorkletNode(this.ctx, "pcm-16k-processor");
    this.worklet.port.onmessage = (ev: MessageEvent<ArrayBuffer>) => {
      if (performance.now() < this.duckUntil) return;
      this.preRoll.push(ev.data);
      if (this.preRoll.length > 20) this.preRoll.shift(); // 20 * 100ms = 2s pre-roll
      this.onChunk?.(ev.data);
    };
    source.connect(this.worklet);
    this.worklet.connect(this.ctx.destination);
  }

  flushPreRoll(sendFn: (pcm: ArrayBuffer) => void): void {
    for (const buf of this.preRoll) sendFn(buf);
    this.preRoll = [];
  }

  duck(ms = 900): void {
    this.duckUntil = performance.now() + ms;
  }

  stop(): void {
    this.worklet?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    void this.ctx?.close();
    this.worklet = null;
    this.stream = null;
    this.ctx = null;
    this.preRoll = [];
  }
}

export class AudioPlayer {
  private ctx: AudioContext | null = null;
  private nextTime = 0;
  private activeNodes: Set<AudioBufferSourceNode> = new Set();

  private ensureCtx(): AudioContext {
    if (!this.ctx || this.ctx.state === "closed") {
      this.ctx = new AudioContext({ sampleRate: 24000 });
      this.nextTime = this.ctx.currentTime;
    }
    if (this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  enqueuePcm24k(pcmBytes: ArrayBuffer): void {
    const ctx = this.ensureCtx();
    const int16 = new Int16Array(pcmBytes);
    if (int16.length === 0) return;
    const float32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) float32[i] = int16[i] / 0x8000;

    const buf = ctx.createBuffer(1, float32.length, 24000);
    buf.copyToChannel(float32, 0);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);

    const startAt = Math.max(ctx.currentTime + 0.02, this.nextTime);
    this.nextTime = startAt + buf.duration;
    this.activeNodes.add(src);
    src.onended = () => this.activeNodes.delete(src);
    src.start(startAt);
  }

  flush(): void {
    for (const node of this.activeNodes) {
      try {
        node.stop();
      } catch {
        // Ignore already-stopped nodes
      }
    }
    this.activeNodes.clear();
    if (this.ctx) this.nextTime = this.ctx.currentTime;
  }

  playStopChime(spokenText = "STOP. Safety verification required."): void {
    this.flush();
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "square";
    osc.frequency.setValueAtTime(880, now);
    osc.frequency.setValueAtTime(520, now + 0.14);
    gain.gain.setValueAtTime(0.18, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.38);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.4);
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
        const u = new SpeechSynthesisUtterance(spokenText);
        u.rate = 1.05;
        window.speechSynthesis.speak(u);
      } catch {
        // Ignore TTS failures in headless or unsupported browsers
      }
    }
  }
}
