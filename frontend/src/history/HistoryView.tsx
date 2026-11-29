import { useEffect, useState } from "react";
import { ApiError, api } from "../api/client";
import type { TranscriptEntry, TranscriptSummary } from "../api/types";

/** Past meetings (saved transcripts), newest first; select one to read it. */
export function HistoryView() {
  const [meetings, setMeetings] = useState<TranscriptSummary[] | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [entries, setEntries] = useState<TranscriptEntry[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.transcripts().then((m) => {
      setMeetings(m);
      if (m.length) setSelected(m[0].meeting_id);
    }).catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  }, []);

  useEffect(() => {
    if (!selected) return;
    api.transcript(selected).then(setEntries).catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  }, [selected]);

  return (
    <section className="history">
      <h1>History</h1>
      {error && <p className="form-error" role="alert">{error}</p>}
      {meetings === null && !error && <p className="muted">Loading…</p>}
      {meetings?.length === 0 && <p className="muted">No saved meetings yet.</p>}
      {meetings && meetings.length > 0 && (
        <>
          <ul className="meeting-list" aria-label="Past meetings">
            {meetings.map((m) => (
              <li key={m.meeting_id}>
                <button className={m.meeting_id === selected ? "selected" : ""} aria-pressed={m.meeting_id === selected}
                  onClick={() => setSelected(m.meeting_id)}>
                  <strong>{m.participants.map((p) => p.name).join(", ") || "Meeting"}</strong>
                  <span className="when">
                    {new Date(m.started_at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}
                    {" · "}{m.entries} {m.entries === 1 ? "message" : "messages"}
                  </span>
                </button>
              </li>
            ))}
          </ul>
          <div className="history-transcript transcript" role="log" aria-label="Transcript">
            {entries.map((e) => (
              <div key={e.id} className={`msg ${e.speaker_id === "user" ? "msg-user" : ""}`}>
                <div className="msg-meta">
                  <strong>{e.speaker_name}</strong>
                  <time>{new Date(e.at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</time>
                </div>
                <p>{e.text}{e.interrupted && <span className="muted"> (interrupted)</span>}</p>
              </div>
            ))}
          </div>
        </>
      )}
    </section>
  );
}
