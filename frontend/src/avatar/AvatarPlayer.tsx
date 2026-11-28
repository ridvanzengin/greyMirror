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
const FADE_IN_MS = 150; // idle -> talking
const FADE_OUT_MS = 300; // talking -> idle

/**
 * Draws the avatar on a canvas: the idle loop (a hidden <video> kept on the meeting clock) or,
 * while the character speaks, the talking frames due at this instant.
 *
 * Smoothing: consecutive talking frames are blended at display rate (frames arrive at ~20 fps),
 * and the switches between idle and talking are short crossfades. The idle and talking loops
 * share the same head motion, so the crossfade reads as natural movement, not a cut.
 */
export function AvatarPlayer({ avatar, epochMs, frames }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const video = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const c = canvas.current;
    const v = video.current;
    if (!c || !v || !avatar.frames || !avatar.fps) return;
    const ctx = c.getContext("2d");
    // The last composed talking image, kept so it can fade out after its frames are gone.
    const talk = document.createElement("canvas");
    talk.width = c.width;
    talk.height = c.height;
    const tctx = talk.getContext("2d");
    if (!ctx || !tctx) return;
    const total = avatar.frames;
    const fps = avatar.fps;
    const duration = total / fps;
    let raf = 0;
    let talkingSince = 0; // wall ms when the current talking stretch began (0 = idle)
    let talkingEnded = 0; // wall ms when talking last stopped

    const drawIdle = () => {
      if (v.readyState >= 2) ctx.drawImage(v, 0, 0, c.width, c.height);
    };

    const draw = () => {
      raf = requestAnimationFrame(draw);
      const now = Date.now();
      const target = idleLoopTime(now, epochMs, total, fps);
      if (v.readyState >= 2 && Math.abs(loopDelta(v.currentTime, target, duration)) > RESYNC_S) {
        v.currentTime = target;
      }
      const pair = frames.pick(now);
      if (pair) {
        if (!talkingSince) talkingSince = now;
        tctx.globalAlpha = 1;
        tctx.drawImage(pair.current, 0, 0, c.width, c.height);
        if (pair.next && pair.t > 0) {
          tctx.globalAlpha = pair.t;
          tctx.drawImage(pair.next, 0, 0, c.width, c.height);
        }
        const fadeIn = Math.min(1, (now - talkingSince) / FADE_IN_MS);
        if (fadeIn < 1) drawIdle();
        ctx.globalAlpha = fadeIn;
        ctx.drawImage(talk, 0, 0);
        ctx.globalAlpha = 1;
        return;
      }
      if (talkingSince) {
        talkingSince = 0;
        talkingEnded = now;
      }
      drawIdle();
      const fadeOut = 1 - (now - talkingEnded) / FADE_OUT_MS;
      if (talkingEnded && fadeOut > 0) {
        ctx.globalAlpha = fadeOut;
        ctx.drawImage(talk, 0, 0);
        ctx.globalAlpha = 1;
      }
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
