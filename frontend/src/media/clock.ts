// The meeting clock is shared with the server: idle loops play relative to `epochMs` (wall
// clock, Date.now()), and the server renders talking frames over the idle frame shown at each
// sentence's start. Keeping the idle video on this clock is what makes the switch seamless.

/** Position inside the idle loop (seconds) at wall-clock time `nowMs`. */
export function idleLoopTime(nowMs: number, epochMs: number, frames: number, fps: number): number {
  const duration = frames / fps;
  const t = ((nowMs - epochMs) / 1000) % duration;
  return t < 0 ? t + duration : t;
}

/** Signed difference a - b on a loop of length `duration`, in (-duration/2, duration/2]. */
export function loopDelta(a: number, b: number, duration: number): number {
  let d = (a - b) % duration;
  if (d > duration / 2) d -= duration;
  if (d <= -duration / 2) d += duration;
  return d;
}
