import type { Persona } from "../api/types";
import { Face } from "../ui/common";
import { CopyIcon, EditIcon, PlusIcon, TrashIcon, VideoIcon } from "../ui/icons";

interface Props {
  personas: Persona[];
  loading: boolean;
  onStart: (p: Persona) => void;
  onEdit: (p: Persona) => void;
  onNew: () => void;
  onDuplicate: (p: Persona) => void;
  onDelete: (p: Persona) => void;
}

export function PersonaLibrary({ personas, loading, onStart, onEdit, onNew, onDuplicate, onDelete }: Props) {
  return (
    <section className="library">
      <header className="library-head">
        <div>
          <h1>Personas</h1>
          <p className="muted">Choose who to meet. Each persona has its own personality, voice and face.</p>
        </div>
        <button className="btn btn-primary" onClick={onNew}>
          <PlusIcon /> New persona
        </button>
      </header>

      {loading && <p className="muted">Loading…</p>}
      {!loading && personas.length === 0 && (
        <div className="empty">
          <p>No personas yet.</p>
          <button className="btn btn-primary" onClick={onNew}><PlusIcon /> Create your first persona</button>
        </div>
      )}

      <ul className="persona-grid">
        {personas.map((p) => (
          <li key={p.id} className="persona-card">
            <div className="persona-card-top">
              <Face name={p.name} avatarId={p.avatar_id} size={64} />
              <div className="persona-card-text">
                <h2>{p.name}</h2>
                {p.role && <p className="persona-role">{p.role}</p>}
              </div>
            </div>
            {p.description && <p className="persona-desc">{p.description}</p>}
            {p.personality_traits.length > 0 && (
              <ul className="chips">
                {p.personality_traits.slice(0, 5).map((t) => <li key={t} className="chip">{t}</li>)}
              </ul>
            )}
            <div className="persona-actions">
              <button className="btn btn-primary" onClick={() => onStart(p)}>
                <VideoIcon /> Start meeting
              </button>
              <span className="spacer" />
              <button className="icon-btn" title="Edit" aria-label={`Edit ${p.name}`} onClick={() => onEdit(p)}><EditIcon /></button>
              <button className="icon-btn" title="Duplicate" aria-label={`Duplicate ${p.name}`} onClick={() => onDuplicate(p)}><CopyIcon /></button>
              <button className="icon-btn danger" title="Delete" aria-label={`Delete ${p.name}`} onClick={() => onDelete(p)}><TrashIcon /></button>
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
