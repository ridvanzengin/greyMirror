import { useEffect, useRef } from "react";
import type { MeetingAvatar } from "../api/types";
import { idleLoopTime, loopDelta } from "../media/clock";
import type { FrameBuffer } from "../media/frameBuffer";

interface Props {
  avatar: MeetingAvatar;
  epochMs: number;
  frames: FrameBuffer<ImageBitmap>;
}

const RESYNC_S = 0.12; // re-seek the idle video if it drifts more than ~3 frames off the clock

/**
 * Draws the avatar on a canvas: the idle loop (a hidden <video> kept on the meeting clock) or,
 * while the character speaks, the talking frame due at this instant. Both are rendered over the
 * same idle frames, so switching between them is seamless.
 */
export function AvatarPlayer({ avatar, epochMs, frames }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const video = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const c = canvas.current;
    const v = video.current;
    if (!c || !v || !avatar.frames || !avatar.fps) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const total = avatar.frames;
    const fps = avatar.fps;
    const duration = total / fps;
    let raf = 0;

    const draw = () => {
      raf = requestAnimationFrame(draw);
      const now = Date.now();
      const talking = frames.pick(now);
      const target = idleLoopTime(now, epochMs, total, fps);
      if (v.readyState >= 2 && Math.abs(loopDelta(v.currentTime, target, duration)) > RESYNC_S) {
        v.currentTime = target;
      }
      if (talking) ctx.drawImage(talking, 0, 0, c.width, c.height);
      else if (v.readyState >= 2) ctx.drawImage(v, 0, 0, c.width, c.height);
    };
    v.play().catch(() => {
      /* autoplay of a muted video is allowed; ignore transient errors */
    });
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [avatar, epochMs, frames]);

  return (
    <>
      <canvas ref={canvas} className="avatar-canvas" width={avatar.width ?? 1024} height={avatar.height ?? 576} />
      <video ref={video} src={avatar.idle_url} muted loop playsInline preload="auto" style={{ display: "none" }} />
    </>
  );
}
