import { useCallback, useEffect, useState } from "react";
import { ApiError, api } from "./api/client";
import type { Health, Persona } from "./api/types";
import { MeetingView } from "./meeting/MeetingView";
import { useMeeting } from "./meeting/useMeeting";
import { PersonaEditor } from "./personas/PersonaEditor";
import { PersonaLibrary } from "./personas/PersonaLibrary";
import { HistoryView } from "./history/HistoryView";
import { CloseIcon } from "./ui/icons";

type Editing = { persona: Persona | null } | null;

export function App() {
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [loading, setLoading] = useState(true);
  const [editing, setEditing] = useState<Editing>(null);
  const [inMeeting, setInMeeting] = useState<Persona | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [tab, setTab] = useState<"personas" | "history">("personas");
  const meeting = useMeeting();

  const reload = useCallback(async () => {
    try {
      setPersonas(await api.personas());
    } catch (e) {
      setNotice(e instanceof ApiError ? e.message : "Cannot reach the backend. Is it running on port 8000?");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void reload();
  }, [reload]);

  const act = async (fn: () => Promise<unknown>) => {
    try {
      await fn();
      await reload();
    } catch (e) {
      setNotice(e instanceof ApiError ? e.message : String(e));
    }
  };

  const error = notice ?? meeting.error;

  return (
    <div className="app">
      {inMeeting ? (
        <MeetingView meeting={meeting} title={`Meeting with ${inMeeting.name}`} onLeave={() => setInMeeting(null)} />
      ) : (
        <div className="lobby">
          <nav className="brand">
            <span className="logo" aria-hidden />
            <span>greyMirror</span>
            <div className="nav-tabs" role="tablist">
              <button role="tab" aria-selected={tab === "personas"} className={tab === "personas" ? "active" : ""}
                onClick={() => setTab("personas")}>Personas</button>
              <button role="tab" aria-selected={tab === "history"} className={tab === "history" ? "active" : ""}
                onClick={() => setTab("history")}>History</button>
            </div>
            <span className="spacer" />
            <EngineStatus />
          </nav>
          {tab === "history" ? <HistoryView /> : <PersonaLibrary
            personas={personas}
            loading={loading}
            onStart={(p) => {
              setInMeeting(p);
              void meeting.start(p.id);
            }}
            onEdit={(p) => setEditing({ persona: p })}
            onNew={() => setEditing({ persona: null })}
            onDuplicate={(p) => act(() => api.duplicatePersona(p.id))}
            onDelete={(p) => {
              if (confirm(`Delete ${p.name}? This cannot be undone.`)) void act(() => api.deletePersona(p.id));
            }}
          />}
        </div>
      )}

      {editing && (
        <PersonaEditor
          persona={editing.persona}
          onClose={() => setEditing(null)}
          onSaved={() => {
            setEditing(null);
            void reload();
          }}
        />
      )}

      {error && (
        <div className="toast" role="alert">
          <span>{error}</span>
          <button className="icon-btn" aria-label="Dismiss" onClick={() => { setNotice(null); meeting.dismissError(); }}>
            <CloseIcon />
          </button>
        </div>
      )}
    </div>
  );
}

/** Small health indicator: which local engines are loaded. */
function EngineStatus() {
  const [health, setHealth] = useState<Health | null>(null);
  useEffect(() => {
    let alive = true;
    const poll = () => api.health().then((h) => alive && setHealth(h)).catch(() => alive && setHealth(null));
    void poll();
    const id = setInterval(poll, 5000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);
  if (!health) return <span className="engine-status muted"><span className="dot" /> Backend offline</span>;
  const m = health.memory;
  const label: Record<string, string> = { llm: "LLM", stt: "Speech-to-text", tts: "Voice", avatar: "Avatar" };
  return (
    <ul className="engine-status" aria-label="Engine status">
      {health.engines.map((e) => (
        <li key={e.name} title={e.detail + (e.memory_gb != null ? ` · ${e.memory_gb.toFixed(1)} GB` : "")}>
          <span className={`dot ${e.ready ? "dot-live" : "dot-bad"}`} />
          {label[e.name.split(".")[0]] ?? e.name}
        </li>
      ))}
      {m && (
        <li title={`backend ${m.backend_gb.toFixed(1)} GB (includes voice and voice detection)`}>
          {(m.system_total_gb - m.system_available_gb).toFixed(1)} / {m.system_total_gb.toFixed(0)} GB used
        </li>
      )}
    </ul>
  );
}
