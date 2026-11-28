import { useEffect, useState, type FormEvent } from "react";
import { ApiError, api, emptyPersona } from "../api/client";
import type { AvatarSummary, Persona, PersonaFields, Voice } from "../api/types";
import { Face } from "../ui/common";
import { CloseIcon } from "../ui/icons";

interface Props {
  persona: Persona | null; // null = create
  onSaved: (p: Persona) => void;
  onClose: () => void;
}

function fieldsOf(p: Persona | null): PersonaFields {
  if (!p) return emptyPersona();
  const { id: _id, created_at: _c, updated_at: _u, ...fields } = p;
  return fields;
}

export function PersonaEditor({ persona, onSaved, onClose }: Props) {
  const [f, setF] = useState<PersonaFields>(() => fieldsOf(persona));
  const [traits, setTraits] = useState(() => fieldsOf(persona).personality_traits.join(", "));
  const [voices, setVoices] = useState<Voice[]>([]);
  const [avatars, setAvatars] = useState<AvatarSummary[]>([]);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.voices().then(setVoices).catch(() => setVoices([]));
    api.avatars().then(setAvatars).catch(() => setAvatars([]));
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const set = <K extends keyof PersonaFields>(key: K, value: PersonaFields[K]) => setF((x) => ({ ...x, [key]: value }));

  async function submit(e: FormEvent) {
    e.preventDefault();
    setSaving(true);
    setError(null);
    const fields = { ...f, personality_traits: traits.split(",").map((t) => t.trim()).filter(Boolean) };
    try {
      onSaved(persona ? await api.updatePersona(persona.id, fields) : await api.createPersona(fields));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <form className="modal editor" onSubmit={submit} aria-labelledby="editor-title">
        <header className="modal-head">
          <h2 id="editor-title">{persona ? `Edit ${persona.name}` : "New persona"}</h2>
          <button type="button" className="icon-btn" aria-label="Close" onClick={onClose}><CloseIcon /></button>
        </header>

        <div className="editor-body">
          <fieldset>
            <legend>Identity</legend>
            <label>Name<input required maxLength={80} value={f.name} onChange={(e) => set("name", e.target.value)} autoFocus /></label>
            <label>Role or expertise<input maxLength={200} value={f.role} placeholder="e.g. Senior product designer"
              onChange={(e) => set("role", e.target.value)} /></label>
            <label>Description<textarea rows={2} maxLength={500} value={f.description}
              placeholder="One or two sentences about who this is" onChange={(e) => set("description", e.target.value)} /></label>
          </fieldset>

          <fieldset>
            <legend>Personality</legend>
            <label>Personality traits<input value={traits} placeholder="warm, witty, curious"
              onChange={(e) => setTraits(e.target.value)} /><small>Separate with commas.</small></label>
            <label>Communication style<textarea rows={2} maxLength={1000} value={f.communication_style}
              placeholder="How they talk: tone, pace, habits" onChange={(e) => set("communication_style", e.target.value)} /></label>
            <label>Background and biography<textarea rows={4} maxLength={4000} value={f.background}
              onChange={(e) => set("background", e.target.value)} /></label>
            <label>System instructions<textarea rows={3} maxLength={4000} value={f.system_instructions}
              placeholder="Extra rules for the model, e.g. topics to avoid"
              onChange={(e) => set("system_instructions", e.target.value)} /></label>
          </fieldset>

          <fieldset>
            <legend>Voice and appearance</legend>
            <label>Voice
              <select value={f.voice_id ?? ""} onChange={(e) => set("voice_id", e.target.value || null)}>
                <option value="">Default voice</option>
                {voices.map((v) => <option key={v.id} value={v.id}>{v.label}</option>)}
              </select>
            </label>
            <div className="field">
              <span className="field-label">Avatar</span>
              <div className="avatar-picker" role="radiogroup" aria-label="Avatar">
                <button type="button" role="radio" aria-checked={f.avatar_id === null}
                  className={`avatar-option ${f.avatar_id === null ? "selected" : ""}`} onClick={() => set("avatar_id", null)}>
                  <Face name={f.name || "?"} avatarId={null} size={56} /><span>No video</span>
                </button>
                {avatars.map((a) => (
                  <button type="button" role="radio" key={a.id} aria-checked={f.avatar_id === a.id}
                    className={`avatar-option ${f.avatar_id === a.id ? "selected" : ""}`} onClick={() => set("avatar_id", a.id)}>
                    <Face name={a.name} avatarId={a.id} size={56} /><span>{a.name}</span>
                  </button>
                ))}
              </div>
            </div>
          </fieldset>

          <fieldset>
            <legend>Conversation history</legend>
            <div className="row">
              <label>Turns remembered
                <input type="number" min={1} max={200} value={f.history.max_turns}
                  onChange={(e) => set("history", { ...f.history, max_turns: Number(e.target.value) || 1 })} />
              </label>
              <label className="check">
                <input type="checkbox" checked={f.history.persist}
                  onChange={(e) => set("history", { ...f.history, persist: e.target.checked })} />
                Save transcripts
              </label>
            </div>
          </fieldset>
        </div>

        <footer className="modal-foot">
          {error && <p className="form-error" role="alert">{error}</p>}
          <span className="spacer" />
          <button type="button" className="btn" onClick={onClose}>Cancel</button>
          <button type="submit" className="btn btn-primary" disabled={saving}>{saving ? "Saving…" : "Save"}</button>
        </footer>
      </form>
    </div>
  );
}
