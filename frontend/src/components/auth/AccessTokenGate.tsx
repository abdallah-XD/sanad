import { type FormEvent, type ReactNode, useState } from "react";
import { getAccessToken, setAccessToken } from "../../services/api";

type Props = { children: ReactNode };

export function AccessTokenGate({ children }: Props) {
  const required = import.meta.env.VITE_REQUIRE_AUTH === "true";
  const [token, setToken] = useState(getAccessToken());
  const [unlocked, setUnlocked] = useState(!required || Boolean(getAccessToken()));

  if (!required || unlocked) return <>{children}</>;

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const value = token.trim();
    if (!value) return;
    setAccessToken(value);
    setUnlocked(true);
  };

  return (
    <main style={{ minHeight: "100vh", display: "grid", placeItems: "center", padding: 24, background: "#111827", color: "#f9fafb" }}>
      <form onSubmit={submit} style={{ width: "min(100%, 420px)", display: "grid", gap: 12, padding: 24, borderRadius: 16, background: "#1f2937" }}>
        <h1 style={{ margin: 0, fontSize: 22 }}>Secure access</h1>
        <p style={{ margin: 0, color: "#cbd5e1" }}>Enter the application access token configured on the backend.</p>
        <input
          type="password"
          value={token}
          onChange={(event) => setToken(event.target.value)}
          autoComplete="current-password"
          placeholder="Application access token"
          style={{ padding: 12, borderRadius: 8, border: "1px solid #475569", background: "#0f172a", color: "#f8fafc" }}
        />
        <button type="submit" style={{ padding: 12, border: 0, borderRadius: 8, cursor: "pointer", background: "#38bdf8", color: "#082f49", fontWeight: 700 }}>Continue</button>
      </form>
    </main>
  );
}

