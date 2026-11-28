// Mirrors backend/app/personas/models.py and the /ws/meeting protocol (backend/app/api/conversation.py).

export interface HistorySettings {
  max_turns: number;
  persist: boolean;
}

export interface PersonaFields {
  name: string;
  description: string;
  personality_traits: string[];
  background: string;
  role: string;
  communication_style: string;
  system_instructions: string;
  voice_id: string | null;
  avatar_id: string | null;
  history: HistorySettings;
}

export interface Persona extends PersonaFields {
  id: string;
  created_at: string;
  updated_at: string;
}

export interface Voice {
  id: string;
  label: string;
  language: string;
  tags: string[];
}

export interface AvatarSummary {
  id: string;
  name: string;
  source: string;
  license: string;
}

export interface EngineStatus {
  name: string;
  ready: boolean;
  detail: string;
  memory_gb: number | null;
}

export interface Health {
  ok: boolean;
  engines: EngineStatus[];
  memory: { backend_gb: number; system_available_gb: number; system_total_gb: number };
}

export interface TranscriptSummary {
  meeting_id: string;
  started_at: string;
  participants: { id: string; name: string }[];
  entries: number;
}

// ---------------------------------------------------------------- meeting protocol

export interface MeetingAvatar {
  id: string;
  ready: boolean;
  idle_url: string;
  portrait_url: string;
  frames?: number;
  fps?: number; // idle-loop frame rate
  talk_fps?: number; // talking-frame rate
  width?: number;
  height?: number;
}

export interface MeetingParticipant {
  id: string;
  name: string;
  voice_id: string | null;
  avatar: MeetingAvatar | null;
}

export interface TranscriptEntry {
  id: string;
  speaker_id: string;
  speaker_name: string;
  text: string;
  at: string;
  interrupted: boolean;
}

export type ServerMessage =
  | { type: "meeting_started"; meeting_id: string; clock: { epoch_ms: number }; participants: MeetingParticipant[] }
  | { type: "avatar_ready"; participant_id: string; avatar: MeetingAvatar }
  | { type: "transcript"; entry: TranscriptEntry }
  | { type: "reply_started"; turn_id: string; speaker_id: string }
  | { type: "reply_text"; turn_id: string; delta: string }
  | {
      type: "audio"; turn_id: string; seq: number; text: string; start_at: number; duration_ms: number;
      sample_rate: number; format: "pcm_s16le"; bytes: number;
    }
  | { type: "video_frame"; turn_id: string; seq: number; i: number; at: number; idle_index: number; bytes: number }
  | { type: "reply_done"; turn_id: string; interrupted: boolean }
  | { type: "user_speaking"; speaking: boolean; transcribing?: boolean }
  | { type: "barge_in" }
  | { type: "error"; message: string }
  | { type: "meeting_ended"; meeting_id: string };

/** Messages whose JSON header is followed by one binary frame. */
export type BinaryMessage = Extract<ServerMessage, { type: "audio" } | { type: "video_frame" }>;

export type ClientMessage =
  | { type: "start"; persona_id: string }
  | { type: "user_text"; text: string }
  | { type: "mic"; on: boolean }
  | { type: "interrupt" }
  | { type: "end" };
