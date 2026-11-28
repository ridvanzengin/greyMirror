// Talking-head frames arrive ahead of time, each stamped with the wall-clock time `at` it should
// be shown and an `order` (sentences of a reply get increasing orders). The player asks for the
// frames to show *now*; when none applies it shows the idle loop.
//
// Each sentence is rendered a little past its audio so the mouth closes naturally; when that
// tail overlaps the next sentence, the newer sentence (higher order) wins.

interface Frame<T> {
  at: number;
  order: number;
  item: T;
}

export interface FramePair<T> {
  current: T;
  /** The following frame of the same sentence, for blending; null if none is close enough. */
  next: T | null;
  /** How far `now` is between `current` and `next` (0..1). */
  t: number;
}

export class FrameBuffer<T> {
  private frames: Frame<T>[] = [];

  constructor(
    private frameIntervalMs: number,
    private dispose: (item: T) => void = () => {},
  ) {}

  setInterval(ms: number) {
    this.frameIntervalMs = ms;
  }

  push(at: number, item: T, order = 0): void {
    let i = this.frames.length; // frames normally arrive in order; keep the list sorted anyway
    while (i > 0 && this.frames[i - 1].at > at) i--;
    this.frames.splice(i, 0, { at, order, item });
  }

  /**
   * The frames for `now`, or null to show idle. A frame stays valid for 1.5 intervals, so one
   * slightly late frame does not flash idle. Frames that can no longer be shown are disposed.
   */
  pick(now: number): FramePair<T> | null {
    const valid = this.frameIntervalMs * 1.5;
    let best: Frame<T> | null = null;
    for (const f of this.frames) {
      if (f.at > now) break;
      if (now - f.at > valid) continue;
      if (!best || f.order > best.order || (f.order === best.order && f.at > best.at)) best = f;
    }
    // Drop what is behind the chosen frame: older sentences, and past frames.
    this.frames = this.frames.filter((f) => {
      const keep = best
        ? f === best || (f.order >= best.order && f.at > best.at)
        : now - f.at <= valid;
      if (!keep) this.dispose(f.item);
      return keep;
    });
    if (!best) return null;
    const next = this.frames.find((f) => f !== best && f.order === best!.order && f.at > best!.at);
    if (!next || next.at - best.at > valid) return { current: best.item, next: null, t: 0 };
    return { current: best.item, next: next.item, t: Math.min(1, (now - best.at) / (next.at - best.at)) };
  }

  clear(): void {
    for (const f of this.frames) this.dispose(f.item);
    this.frames = [];
  }

  get size(): number {
    return this.frames.length;
  }
}
