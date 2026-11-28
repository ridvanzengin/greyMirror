import type { AvatarSummary, Health, Persona, PersonaFields, TranscriptEntry, TranscriptSummary, Voice } from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: init?.body ? { "Content-Type": "application/json" } : undefined,
  });
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      // FastAPI: {"detail": "text"} or {"detail": [{loc, msg}, ...]} for validation errors
      if (typeof body.detail === "string") message = body.detail;
      else if (Array.isArray(body.detail))
        message = body.detail.map((d: { loc: string[]; msg: string }) => `${d.loc.at(-1)}: ${d.msg}`).join("; ");
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, message);
  }
  return res.status === 204 ? (undefined as T) : res.json();
}

export const api = {
  health: () => request<Health>("/api/health"),
  voices: () => request<Voice[]>("/api/voices"),
  avatars: () => request<AvatarSummary[]>("/api/avatars"),
  portraitUrl: (avatarId: string) => `/api/avatars/${avatarId}/portrait`,
  transcripts: () => request<TranscriptSummary[]>("/api/transcripts"),
  transcript: (meetingId: string) => request<TranscriptEntry[]>(`/api/transcripts/${meetingId}`),

  personas: () => request<Persona[]>("/api/personas"),
  createPersona: (fields: PersonaFields) =>
    request<Persona>("/api/personas", { method: "POST", body: JSON.stringify(fields) }),
  updatePersona: (id: string, fields: PersonaFields) =>
    request<Persona>(`/api/personas/${id}`, { method: "PUT", body: JSON.stringify(fields) }),
  deletePersona: (id: string) => request<void>(`/api/personas/${id}`, { method: "DELETE" }),
  duplicatePersona: (id: string) => request<Persona>(`/api/personas/${id}/duplicate`, { method: "POST" }),
};

export function emptyPersona(): PersonaFields {
  return {
    name: "",
    description: "",
    personality_traits: [],
    background: "",
    role: "",
    communication_style: "",
    system_instructions: "",
    voice_id: null,
    avatar_id: null,
    history: { max_turns: 20, persist: true },
  };
}
