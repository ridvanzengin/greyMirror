import { useCallback, useEffect, useRef, useState } from "react";
import type { ClientMessage, MeetingAvatar, MeetingParticipant, TranscriptEntry } from "../api/types";
import { AudioScheduler } from "../media/audioScheduler";
import { FrameBuffer } from "../media/frameBuffer";
import { MessageAssembler } from "./protocol";

export type MeetingStatus = "idle" | "connecting" | "live" | "ended" | "error";

export interface Caption {
  speakerId: string;
  speakerName: string;
  text: string;
  startMs: number;
  endMs: number;
}

export interface MeetingApi {
  status: MeetingStatus;
  error: string | null;
  meetingId: string | null;
  epochMs: number;
  participants: MeetingParticipant[];
  transcript: TranscriptEntry[];
  /** Participant id whose reply is being generated but has not started playing yet. */
  thinking: string | null;
  speakerMuted: boolean;
  setSpeakerMuted: (muted: boolean) => void;
  start: (personaId: string) => Promise<void>;
  send: (text: string) => void;
  interrupt: () => void;
  end: () => void;
  dismissError: () => void;
  /** Frame buffer of a participant's talking video (read every animation frame). */
  frames: (participantId: string) => FrameBuffer<ImageBitmap>;
  /** Caption to show at `nowMs`, if any. */
  captionAt: (nowMs: number) => Caption | null;
  /** Whether a participant's audio is playing at `nowMs`. */
  speakingAt: (participantId: string, nowMs: number) => boolean;
}

function wsUrl(): string {
  return `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/meeting`;
}

export function useMeeting(): MeetingApi {
  const [status, setStatus] = useState<MeetingStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [meetingId, setMeetingId] = useState<string | null>(null);
  const [epochMs, setEpochMs] = useState(0);
  const [participants, setParticipants] = useState<MeetingParticipant[]>([]);
  const [transcript, setTranscript] = useState<TranscriptEntry[]>([]);
  const [thinking, setThinking] = useState<string | null>(null);
  const [speakerMuted, setSpeakerMutedState] = useState(false);

  // Media state is mutated at frame rate, so it lives in refs, not React state.
  const ws = useRef<WebSocket | null>(null);
  const audio = useRef<AudioScheduler | null>(null);
  const buffers = useRef(new Map<string, FrameBuffer<ImageBitmap>>());
  const captions = useRef<Caption[]>([]);
  const turnSpeaker = useRef(new Map<string, string>());
  const cancelledTurns = useRef(new Set<string>());
  const names = useRef(new Map<string, string>());
  const talkFps = useRef(new Map<string, number>());

  const frames = useCallback((pid: string) => {
    let fb = buffers.current.get(pid);
    if (!fb) {
      fb = new FrameBuffer<ImageBitmap>(1000 / (talkFps.current.get(pid) ?? 20), (b) => b.close());
      buffers.current.set(pid, fb);
    }
    return fb;
  }, []);

  const rememberAvatar = useCallback((pid: string, avatar: MeetingAvatar | null) => {
    if (avatar?.talk_fps) {
      talkFps.current.set(pid, avatar.talk_fps);
      buffers.current.get(pid)?.setInterval(1000 / avatar.talk_fps);
    }
  }, []);

  /** Stop local playback of everything the character was saying (barge-in / interrupt). */
  const stopLocal = useCallback(() => {
    for (const turn of turnSpeaker.current.keys()) cancelledTurns.current.add(turn);
    audio.current?.stopAll();
    for (const fb of buffers.current.values()) fb.clear();
    captions.current = [];
    setThinking(null);
  }, []);

  const sendMsg = useCallback((msg: ClientMessage) => {
    if (ws.current?.readyState === WebSocket.OPEN) ws.current.send(JSON.stringify(msg));
  }, []);

  const cleanup = useCallback(() => {
    ws.current?.close();
    ws.current = null;
    audio.current?.close();
    audio.current = null;
    for (const fb of buffers.current.values()) fb.clear();
    buffers.current.clear();
    captions.current = [];
    turnSpeaker.current.clear();
    cancelledTurns.current.clear();
  }, []);

  useEffect(() => cleanup, [cleanup]);

  const start = useCallback(
    async (personaId: string) => {
      cleanup();
      setError(null);
      setTranscript([]);
      setParticipants([]);
      setMeetingId(null);
      setStatus("connecting");
      // Created inside the click handler: browsers only allow audio after a user gesture.
      audio.current = new AudioScheduler();
      audio.current.setMuted(speakerMuted);
      await audio.current.resume();

      const socket = new WebSocket(wsUrl());
      socket.binaryType = "arraybuffer";
      ws.current = socket;
      const assembler = new MessageAssembler();

      socket.onopen = () => socket.send(JSON.stringify({ type: "start", persona_id: personaId }));
      socket.onerror = () => {
        setError("Lost connection to the backend. Is it running on port 8000?");
        setStatus("error");
      };
      socket.onclose = () => {
        if (ws.current === socket) setStatus((s) => (s === "live" || s === "connecting" ? "ended" : s));
      };
      socket.onmessage = (ev) => {
        const incoming = assembler.feed(ev.data);
        if (!incoming) return;
        const { msg } = incoming;
        switch (msg.type) {
          case "meeting_started":
            setMeetingId(msg.meeting_id);
            setEpochMs(msg.clock.epoch_ms);
            setParticipants(msg.participants);
            for (const p of msg.participants) {
              names.current.set(p.id, p.name);
              rememberAvatar(p.id, p.avatar);
            }
            setStatus("live");
            break;
          case "avatar_ready":
            rememberAvatar(msg.participant_id, msg.avatar);
            setParticipants((ps) => ps.map((p) => (p.id === msg.participant_id ? { ...p, avatar: msg.avatar } : p)));
            break;
          case "transcript":
            setTranscript((t) => [...t, msg.entry]);
            break;
          case "reply_started":
            turnSpeaker.current.set(msg.turn_id, msg.speaker_id);
            setThinking(msg.speaker_id);
            break;
          case "audio": {
            if (cancelledTurns.current.has(msg.turn_id) || !audio.current || !("data" in incoming)) break;
            const speakerId = turnSpeaker.current.get(msg.turn_id) ?? "";
            const { startMs, endMs } = audio.current.schedule(incoming.data, msg.sample_rate, msg.start_at);
            captions.current.push({
              speakerId, speakerName: names.current.get(speakerId) ?? "", text: msg.text, startMs, endMs,
            });
            if (msg.seq === 0) setThinking(null);
            break;
          }
          case "video_frame": {
            if (cancelledTurns.current.has(msg.turn_id) || !("data" in incoming)) break;
            const pid = turnSpeaker.current.get(msg.turn_id);
            if (!pid) break;
            const turn = msg.turn_id;
            createImageBitmap(new Blob([incoming.data], { type: "image/jpeg" })).then((bmp) => {
              if (cancelledTurns.current.has(turn)) bmp.close();
              else frames(pid).push(msg.at, bmp);
            });
            break;
          }
          case "reply_done":
            if (msg.interrupted) stopLocal();
            setThinking(null);
            break;
          case "error":
            setError(msg.message);
            break;
          case "meeting_ended":
            setStatus("ended");
            cleanup();
            break;
        }
      };
    },
    [cleanup, frames, rememberAvatar, speakerMuted, stopLocal],
  );

  const send = useCallback(
    (text: string) => {
      const t = text.trim();
      if (!t) return;
      // Talking over the character interrupts it, like in a real call.
      stopLocal();
      sendMsg({ type: "user_text", text: t });
    },
    [sendMsg, stopLocal],
  );

  const interrupt = useCallback(() => {
    stopLocal();
    sendMsg({ type: "interrupt" });
  }, [sendMsg, stopLocal]);

  const end = useCallback(() => {
    stopLocal();
    if (ws.current?.readyState === WebSocket.OPEN) sendMsg({ type: "end" });
    else {
      cleanup();
      setStatus("ended");
    }
  }, [cleanup, sendMsg, stopLocal]);

  const setSpeakerMuted = useCallback((muted: boolean) => {
    setSpeakerMutedState(muted);
    audio.current?.setMuted(muted);
  }, []);

  const captionAt = useCallback((nowMs: number) => {
    captions.current = captions.current.filter((c) => c.endMs > nowMs - 1000);
    return captions.current.find((c) => c.startMs <= nowMs && nowMs < c.endMs + 300) ?? null;
  }, []);

  const speakingAt = useCallback(
    (pid: string, nowMs: number) => captions.current.some((c) => c.speakerId === pid && c.startMs <= nowMs && nowMs < c.endMs),
    [],
  );

  return {
    status, error, meetingId, epochMs, participants, transcript, thinking, speakerMuted, setSpeakerMuted,
    start, send, interrupt, end, dismissError: () => setError(null), frames, captionAt, speakingAt,
  };
}
