import { describe, expect, it } from "vitest";
import { MessageAssembler } from "../meeting/protocol";
import { contextTimeFor, pcm16ToFloat32 } from "./audioScheduler";
import { idleLoopTime, loopDelta } from "./clock";
import { FrameBuffer } from "./frameBuffer";

describe("clock", () => {
  it("maps wall clock to a position in the idle loop", () => {
    // 250 frames at 25 fps = 10 s loop
    expect(idleLoopTime(1000 + 3500, 1000, 250, 25)).toBeCloseTo(3.5);
    expect(idleLoopTime(1000 + 12_000, 1000, 250, 25)).toBeCloseTo(2);
    expect(idleLoopTime(0, 1000, 250, 25)).toBeCloseTo(9); // before epoch wraps backwards
  });

  it("computes the shortest signed distance on a loop", () => {
    expect(loopDelta(9.9, 0.1, 10)).toBeCloseTo(-0.2);
    expect(loopDelta(0.1, 9.9, 10)).toBeCloseTo(0.2);
    expect(loopDelta(5, 4, 10)).toBeCloseTo(1);
  });
});

describe("FrameBuffer", () => {
  const cur = <T,>(fb: FrameBuffer<T>, now: number) => fb.pick(now)?.current ?? null;

  it("shows the due frame and falls back to idle when frames run out", () => {
    const disposed: string[] = [];
    const fb = new FrameBuffer<string>(50, (s) => disposed.push(s));
    fb.push(1000, "a");
    fb.push(1050, "b");
    fb.push(1100, "c");
    expect(fb.pick(990)).toBeNull(); // nothing due yet
    expect(cur(fb, 1000)).toBe("a");
    expect(cur(fb, 1060)).toBe("b");
    expect(disposed).toEqual(["a"]);
    expect(cur(fb, 1120)).toBe("c");
    expect(cur(fb, 1170)).toBe("c"); // within 1.5 intervals: hold the last frame
    expect(fb.pick(1200)).toBeNull(); // stale: back to idle
    expect(fb.size).toBe(0);
  });

  it("returns the next frame and a blend factor between them", () => {
    const fb = new FrameBuffer<string>(50);
    fb.push(1000, "a");
    fb.push(1050, "b");
    expect(fb.pick(1025)).toEqual({ current: "a", next: "b", t: 0.5 });
    expect(fb.pick(1050)).toEqual({ current: "b", next: null, t: 0 });
  });

  it("prefers a newer sentence over the previous sentence's tail", () => {
    const disposed: string[] = [];
    const fb = new FrameBuffer<string>(50, (s) => disposed.push(s));
    fb.push(1000, "s0-a", 0);
    fb.push(1050, "s0-tail1", 0);
    fb.push(1100, "s0-tail2", 0);
    fb.push(1040, "s1-a", 1);
    fb.push(1090, "s1-b", 1);
    expect(cur(fb, 1020)).toBe("s0-a");
    expect(cur(fb, 1055)).toBe("s1-a"); // s1 has started: its frames win
    expect(disposed).toContain("s0-tail2"); // the old tail is dropped even though it is in the future
    expect(cur(fb, 1100)).toBe("s1-b");
  });

  it("keeps frames sorted even if they arrive out of order", () => {
    const fb = new FrameBuffer<string>(50);
    fb.push(1050, "b");
    fb.push(1000, "a");
    expect(cur(fb, 1010)).toBe("a");
  });

  it("clear disposes everything", () => {
    const disposed: string[] = [];
    const fb = new FrameBuffer<string>(50, (s) => disposed.push(s));
    fb.push(1, "x");
    fb.push(2, "y");
    fb.clear();
    expect(disposed).toEqual(["x", "y"]);
    expect(fb.pick(2)).toBeNull();
  });
});

describe("audio", () => {
  it("converts 16-bit PCM to floats", () => {
    const f = pcm16ToFloat32(new Int16Array([0, 16384, -32768]).buffer);
    expect(Array.from(f)).toEqual([0, 0.5, -1]);
  });

  it("schedules relative to the AudioContext clock and never in the past", () => {
    expect(contextTimeFor(5_000, 4_000, 10)).toBeCloseTo(11);
    expect(contextTimeFor(3_000, 4_000, 10)).toBe(10);
  });
});

describe("MessageAssembler", () => {
  it("pairs binary frames with the header before them", () => {
    const a = new MessageAssembler();
    expect(a.feed(JSON.stringify({ type: "reply_started", turn_id: "t", speaker_id: "maya" }))).toEqual({
      msg: { type: "reply_started", turn_id: "t", speaker_id: "maya" },
    });
    const header = { type: "audio", turn_id: "t", seq: 0, text: "Hi", start_at: 1, duration_ms: 1,
      sample_rate: 24000, format: "pcm_s16le", bytes: 4 };
    expect(a.feed(JSON.stringify(header))).toBeNull();
    const bin = new ArrayBuffer(4);
    expect(a.feed(bin)).toEqual({ msg: header, data: bin });
    expect(a.feed(new ArrayBuffer(2))).toBeNull(); // stray binary is ignored
  });
});
