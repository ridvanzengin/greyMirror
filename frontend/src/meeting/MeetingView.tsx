import { useEffect, useRef, useState, type FormEvent } from "react";
import type { MeetingParticipant, TranscriptEntry } from "../api/types";
import { AvatarPlayer } from "../avatar/AvatarPlayer";
import { Face, useNow } from "../ui/common";
import {
  ChatIcon, MicIcon, MicOffIcon, PeopleIcon, PhoneOffIcon, SendIcon, SpeakerIcon, SpeakerOffIcon, StopIcon,
} from "../ui/icons";
import type { MeetingApi } from "./useMeeting";

type Panel = "transcript" | "people" | null;

export function MeetingView({ meeting, title, onLeave }: { meeting: MeetingApi; title: string; onLeave: () => void }) {
  const [panel, setPanel] = useState<Panel>("transcript");
  const now = useNow();
  const speaking = meeting.participants.some((p) => meeting.speakingAt(p.id, now));
  const busy = speaking || meeting.thinking !== null;
  const caption = meeting.captionAt(now);
  const [startedAt] = useState(Date.now());

  return (
    <div className={`meeting ${panel ? "with-panel" : ""}`}>
      <header className="topbar">
        <div className="topbar-title">
          <span className={`dot ${meeting.status === "live" ? "dot-live" : ""}`} aria-hidden />
          <h1>{title}</h1>
          <span className="muted timer">{formatElapsed(now - startedAt)}</span>
        </div>
        <span className="muted status-text">{statusText(meeting)}</span>
      </header>

      <main className="stage" aria-label="Meeting stage">
        <div className={`tiles tiles-${Math.max(1, meeting.participants.length)}`}>
          {meeting.participants.map((p) => (
            <ParticipantTile key={p.id} p={p} meeting={meeting} speaking={meeting.speakingAt(p.id, now)}
              thinking={meeting.thinking === p.id} />
          ))}
          {meeting.status === "connecting" && <div className="tile tile-placeholder"><p className="muted">Connecting…</p></div>}
        </div>
        <div className={`self-tile ${meeting.userSpeaking ? "self-speaking" : ""}`} aria-label="You (camera off)">
          <Face name="You" avatarId={null} size={44} />
          <span>{meeting.userSpeaking ? "Listening…" : meeting.transcribing ? "Got it…" : "You"}</span>
          {meeting.micOn ? <MicIcon width={16} height={16} /> : <MicOffIcon width={16} height={16} />}
        </div>
        {caption && (
          <div className="caption" aria-live="polite">
            <strong>{caption.speakerName}</strong> {caption.text}
          </div>
        )}
      </main>

      {panel && (
        <aside className="side-panel">
          <div className="tabs" role="tablist">
            <button role="tab" aria-selected={panel === "transcript"} className={panel === "transcript" ? "active" : ""}
              onClick={() => setPanel("transcript")}>Transcript</button>
            <button role="tab" aria-selected={panel === "people"} className={panel === "people" ? "active" : ""}
              onClick={() => setPanel("people")}>Participants ({meeting.participants.length + 1})</button>
          </div>
          {panel === "transcript"
            ? <Transcript entries={meeting.transcript} thinking={meeting.participants.find((p) => p.id === meeting.thinking)?.name} />
            : <People participants={meeting.participants} now={now} meeting={meeting} />}
          <Composer disabled={meeting.status !== "live"} busy={busy} onSend={meeting.send} />
        </aside>
      )}

      <footer className="controls" aria-label="Meeting controls">
        <div className="controls-group">
          <button className={`ctrl ${meeting.micOn ? "ctrl-on" : "ctrl-off"}`} aria-pressed={meeting.micOn}
            disabled={meeting.status !== "live"} onClick={() => void meeting.toggleMic()}
            title={meeting.micOn ? "Mute microphone" : "Turn on microphone"}>
            {meeting.micOn ? <MicIcon /> : <MicOffIcon />}<span>{meeting.micOn ? "Mute" : "Unmute"}</span>
          </button>
          <button className={`ctrl ${meeting.speakerMuted ? "ctrl-off" : ""}`} aria-pressed={meeting.speakerMuted}
            onClick={() => meeting.setSpeakerMuted(!meeting.speakerMuted)}>
            {meeting.speakerMuted ? <SpeakerOffIcon /> : <SpeakerIcon />}
            <span>{meeting.speakerMuted ? "Unmute" : "Speaker"}</span>
          </button>
          <button className="ctrl" disabled={!busy} onClick={meeting.interrupt} title="Stop the character talking">
            <StopIcon /><span>Interrupt</span>
          </button>
        </div>
        <div className="controls-group">
          <button className={`ctrl ${panel === "transcript" ? "ctrl-on" : ""}`} aria-pressed={panel === "transcript"}
            onClick={() => setPanel(panel === "transcript" ? null : "transcript")}>
            <ChatIcon /><span>Transcript</span>
          </button>
          <button className={`ctrl ${panel === "people" ? "ctrl-on" : ""}`} aria-pressed={panel === "people"}
            onClick={() => setPanel(panel === "people" ? null : "people")}>
            <PeopleIcon /><span>People</span>
          </button>
          <button className="ctrl ctrl-leave" onClick={() => { meeting.end(); onLeave(); }}>
            <PhoneOffIcon /><span>Leave</span>
          </button>
        </div>
      </footer>
    </div>
  );
}

function ParticipantTile({ p, meeting, speaking, thinking }: {
  p: MeetingParticipant; meeting: MeetingApi; speaking: boolean; thinking: boolean;
}) {
  const av = p.avatar;
  return (
    <div className={`tile ${speaking ? "tile-speaking" : ""}`}>
      {av?.ready ? (
        <AvatarPlayer avatar={av} epochMs={meeting.epochMs} frames={meeting.frames(p.id)} />
      ) : (
        <div className="tile-noimage">
          <Face name={p.name} avatarId={av?.id ?? null} size={120} />
          {av && !av.ready && <p className="muted">Preparing video… (voice works already)</p>}
        </div>
      )}
      <div className="tile-label">
        {p.name}
        {thinking && <span className="thinking" aria-label="thinking"><i /><i /><i /></span>}
      </div>
    </div>
  );
}

function Transcript({ entries, thinking }: { entries: TranscriptEntry[]; thinking?: string }) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" }); // newer browsers return a Promise here; don't return it
  }, [entries.length, thinking]);
  return (
    <div className="transcript" role="log" aria-live="polite">
      {entries.length === 0 && <p className="muted center">Say hello to start the conversation.</p>}
      {entries.map((e) => (
        <div key={e.id} className={`msg ${e.speaker_id === "user" ? "msg-user" : ""}`}>
          <div className="msg-meta">
            <strong>{e.speaker_name}</strong>
            <time>{new Date(e.at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</time>
          </div>
          <p>{e.text}{e.interrupted && <span className="muted"> (interrupted)</span>}</p>
        </div>
      ))}
      {thinking && <p className="muted typing">{thinking} is thinking…</p>}
      <div ref={end} />
    </div>
  );
}

function People({ participants, meeting, now }: { participants: MeetingParticipant[]; meeting: MeetingApi; now: number }) {
  return (
    <ul className="people">
      <li><Face name="You" avatarId={null} size={32} /><span>You</span><span className="muted">Organizer</span></li>
      {participants.map((p) => (
        <li key={p.id}>
          <Face name={p.name} avatarId={p.avatar?.id ?? null} size={32} />
          <span>{p.name}</span>
          <span className="muted">{meeting.speakingAt(p.id, now) ? "Speaking" : meeting.thinking === p.id ? "Thinking" : "AI participant"}</span>
        </li>
      ))}
    </ul>
  );
}

function Composer({ disabled, busy, onSend }: { disabled: boolean; busy: boolean; onSend: (t: string) => void }) {
  const [text, setText] = useState("");
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!text.trim()) return;
    onSend(text);
    setText("");
  };
  return (
    <form className="composer" onSubmit={submit}>
      <input value={text} onChange={(e) => setText(e.target.value)} disabled={disabled} aria-label="Message"
        placeholder={busy ? "Type to interrupt…" : "Type a message"} />
      <button type="submit" className="icon-btn" disabled={disabled || !text.trim()} aria-label="Send"><SendIcon /></button>
    </form>
  );
}

function formatElapsed(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

function statusText(m: MeetingApi): string {
  switch (m.status) {
    case "connecting": return "Connecting…";
    case "live":
      if (m.userSpeaking) return "Listening…";
      if (m.transcribing) return "Transcribing…";
      return m.thinking ? "Thinking…" : m.micOn ? "Connected · mic on" : "Connected";
    case "ended": return "Meeting ended";
    case "error": return "Connection problem";
    default: return "";
  }
}
