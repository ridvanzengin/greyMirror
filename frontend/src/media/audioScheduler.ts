// Plays PCM sentences at wall-clock times chosen by the server, so audio lines up with the
// avatar frames scheduled on the same clock.

export function pcm16ToFloat32(bytes: ArrayBuffer): Float32Array<ArrayBuffer> {
  const pcm = new Int16Array(bytes);
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) out[i] = pcm[i] / 32768;
  return out;
}

/** AudioContext time at which wall-clock `startAtMs` happens (never in the past). */
export function contextTimeFor(startAtMs: number, nowMs: number, ctxNow: number): number {
  return ctxNow + Math.max(0, (startAtMs - nowMs) / 1000);
}

interface Scheduled {
  source: AudioBufferSourceNode;
  startMs: number;
  endMs: number;
}

export class AudioScheduler {
  private ctx: AudioContext;
  private gain: GainNode;
  private scheduled: Scheduled[] = [];

  constructor() {
    this.ctx = new AudioContext();
    this.gain = this.ctx.createGain();
    this.gain.connect(this.ctx.destination);
  }

  /** Browsers start AudioContexts suspended until a user gesture; call from a click handler. */
  resume(): Promise<void> {
    return this.ctx.resume();
  }

  schedule(pcm: ArrayBuffer, sampleRate: number, startAtMs: number): { startMs: number; endMs: number } {
    const samples = pcm16ToFloat32(pcm);
    const buffer = this.ctx.createBuffer(1, samples.length, sampleRate);
    buffer.copyToChannel(samples, 0);
    const source = this.ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(this.gain);
    const now = Date.now();
    const when = contextTimeFor(startAtMs, now, this.ctx.currentTime);
    source.start(when);
    const startMs = Math.max(startAtMs, now);
    const entry = { source, startMs, endMs: startMs + buffer.duration * 1000 };
    this.scheduled.push(entry);
    source.onended = () => {
      this.scheduled = this.scheduled.filter((s) => s !== entry);
    };
    return { startMs: entry.startMs, endMs: entry.endMs };
  }

  /** Stop everything playing or queued (barge-in). */
  stopAll(): void {
    for (const s of this.scheduled) {
      try {
        s.source.stop();
      } catch {
        /* not started yet in some browsers */
      }
    }
    this.scheduled = [];
  }

  /** True while scheduled speech covers `nowMs`. */
  isPlaying(nowMs: number): boolean {
    return this.scheduled.some((s) => s.startMs <= nowMs && nowMs < s.endMs);
  }

  /** True if anything is playing or still queued. */
  get busy(): boolean {
    return this.scheduled.length > 0;
  }

  setMuted(muted: boolean): void {
    this.gain.gain.value = muted ? 0 : 1;
  }

  close(): void {
    this.stopAll();
    void this.ctx.close();
  }
}
