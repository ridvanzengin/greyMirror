// Talking-head frames arrive ahead of time, each stamped with the wall-clock time `at` it should
// be shown. The player asks for the frame to show *now*; when none applies, it shows the idle loop.

export class FrameBuffer<T> {
  private frames: { at: number; item: T }[] = [];

  constructor(
    private frameIntervalMs: number,
    private dispose: (item: T) => void = () => {},
  ) {}

  setInterval(ms: number) {
    this.frameIntervalMs = ms;
  }

  push(at: number, item: T): void {
    // Frames normally arrive in order; keep the list sorted anyway.
    let i = this.frames.length;
    while (i > 0 && this.frames[i - 1].at > at) i--;
    this.frames.splice(i, 0, { at, item });
  }

  /**
   * The frame for `now`, or null to show idle. A frame stays valid for 1.5 intervals, so one
   * slightly late frame does not flash idle. Frames older than the returned one are disposed.
   */
  pick(now: number): T | null {
    let idx = -1;
    for (let i = 0; i < this.frames.length && this.frames[i].at <= now; i++) idx = i;
    if (idx < 0) return null;
    for (const f of this.frames.splice(0, idx)) this.dispose(f.item);
    const current = this.frames[0];
    if (now - current.at > this.frameIntervalMs * 1.5) {
      // Stale (end of speech, or frames ran late): drop it and fall back to idle.
      this.frames.shift();
      this.dispose(current.item);
      return null;
    }
    return current.item;
  }

  clear(): void {
    for (const f of this.frames) this.dispose(f.item);
    this.frames = [];
  }

  get size(): number {
    return this.frames.length;
  }
}
