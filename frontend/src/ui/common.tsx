import { useEffect, useState } from "react";
import { api } from "../api/client";

/** Re-render every `ms` milliseconds; returns the current wall-clock time. */
export function useNow(ms = 125): number {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), ms);
    return () => clearInterval(id);
  }, [ms]);
  return now;
}

export function initials(name: string): string {
  return name.split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w[0]!.toUpperCase()).join("") || "?";
}

/** Round avatar: the persona's portrait, or initials on a colour derived from the name. */
export function Face({ name, avatarId, size = 40 }: { name: string; avatarId: string | null; size?: number }) {
  const [failed, setFailed] = useState(false);
  const hue = [...name].reduce((h, c) => (h * 31 + c.charCodeAt(0)) % 360, 7);
  if (avatarId && !failed) {
    return (
      <img className="face" src={api.portraitUrl(avatarId)} alt="" width={size} height={size}
        style={{ width: size, height: size }} onError={() => setFailed(true)} />
    );
  }
  return (
    <span className="face face-initials" style={{ width: size, height: size, fontSize: size * 0.38,
      background: `hsl(${hue} 45% 38%)` }} aria-hidden>
      {initials(name)}
    </span>
  );
}
