import { useEffect, useState } from "react";
import { ActuatorClient } from "../api";
import { IconCheck, IconMoon, IconRefresh, IconSun } from "../components/Icons";
import type { DoctorReport, ServerConnection, ThemePreference } from "../types";

interface ServerViewProps {
  client: ActuatorClient;
  connection: ServerConnection;
  doctor: DoctorReport | null;
  theme: ThemePreference;
  onChangeTheme: (theme: ThemePreference) => void;
  onChangeConnection: (conn: ServerConnection) => void;
  onRefreshDoctor: () => void;
}

export function ServerView({
  client,
  connection,
  doctor,
  theme,
  onChangeTheme,
  onChangeConnection,
  onRefreshDoctor,
}: ServerViewProps) {
  const [remoteUrl, setRemoteUrl] = useState(
    connection.mode === "remote" ? connection.baseUrl : "http://127.0.0.1:8765",
  );
  const [remoteToken, setRemoteToken] = useState(connection.token);
  const [connStatus, setConnStatus] = useState<string | null>(null);
  const [connError, setConnError] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);

  // Hugging Face Hub auth
  const [hubStatus, setHubStatus] = useState<{ saved: boolean; name: string | null } | null>(null);
  const [hfTokenInput, setHfTokenInput] = useState("");
  const [hfMsg, setHfMsg] = useState<string | null>(null);

  useEffect(() => {
    client
      .hubToken()
      .then(setHubStatus)
      .catch(() => setHubStatus(null));
  }, [client]);

  const connectRemote = async () => {
    const cleaned = remoteUrl.trim().replace(/\/+$/, "");
    if (!cleaned) return;
    setTesting(true);
    setConnError(null);
    setConnStatus(null);
    try {
      const testClient = new ActuatorClient({
        mode: "remote",
        baseUrl: cleaned,
        token: remoteToken.trim(),
      });
      const ver = await testClient.version();
      onChangeConnection({
        mode: "remote",
        baseUrl: cleaned,
        token: remoteToken.trim(),
      });
      setConnStatus(`Connected to Actuator ${ver.actuator} at ${cleaned}.`);
    } catch (err) {
      setConnError((err as Error).message);
    } finally {
      setTesting(false);
    }
  };

  const resetLocal = () => {
    setConnError(null);
    setConnStatus("Switched back to local server.");
    onChangeConnection({ mode: "local", baseUrl: "", token: "" });
  };

  const saveHfToken = async () => {
    if (!hfTokenInput.trim()) return;
    setHfMsg(null);
    try {
      const updated = await client.saveHubToken(hfTokenInput.trim());
      setHubStatus(updated);
      setHfTokenInput("");
      setHfMsg(`Signed in as ${updated.name || "Hugging Face user"}.`);
    } catch (err) {
      setHfMsg((err as Error).message);
    }
  };

  const signOutHf = async () => {
    try {
      await client.deleteHubToken();
      setHubStatus({ saved: false, name: null });
      setHfMsg("Signed out of Hugging Face.");
    } catch (err) {
      setHfMsg((err as Error).message);
    }
  };

  return (
    <div className="workspace-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Hardware &amp; Remote</h1>
          <p className="page-sub">
            Attach to a local or remote GPU server, inspect detected hardware, and manage Hub
            access.
          </p>
        </div>
        <div className="header-actions">
          <div className="segmented segmented-sm">
            {(["system", "light", "dark"] as const).map((t) => (
              <button
                key={t}
                type="button"
                className={`seg-btn ${theme === t ? "is-active" : ""}`}
                onClick={() => onChangeTheme(t)}
              >
                {t === "light" && <IconSun size={13} />}
                {t === "dark" && <IconMoon size={13} />}
                {t[0].toUpperCase() + t.slice(1)}
              </button>
            ))}
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={onRefreshDoctor}>
            <IconRefresh size={14} />
            Refresh Diagnostics
          </button>
        </div>
      </div>

      {/* Remote Server Attachment */}
      <section className="panel">
        <div className="panel-head">
          <h2>Server Connection</h2>
          <span className={`pill ${connection.mode === "remote" ? "pill-good" : "pill-neutral"}`}>
            {connection.mode === "remote" ? `Remote: ${connection.baseUrl}` : "Local Server"}
          </span>
        </div>
        <p className="muted">
          Run <code>actuator serve --host 0.0.0.0 --allow-remote</code> on a GPU workstation or
          forward via SSH, then attach this desktop or browser studio directly with its bearer
          token.
        </p>
        <div className="grid-2">
          <label className="field">
            <span>Server URL</span>
            <input
              className="input"
              placeholder="http://gpu-box.local:8765"
              value={remoteUrl}
              onChange={(e) => setRemoteUrl(e.target.value)}
            />
          </label>
          <label className="field">
            <span>Bearer Token</span>
            <input
              className="input"
              type="password"
              placeholder="Paste server token..."
              value={remoteToken}
              onChange={(e) => setRemoteToken(e.target.value)}
            />
          </label>
        </div>
        {connStatus && (
          <div className="banner banner-good">
            <IconCheck size={15} /> {connStatus}
          </div>
        )}
        {connError && <div className="banner banner-bad">{connError}</div>}
        <div className="btn-group">
          <button
            type="button"
            className="btn btn-primary"
            disabled={testing}
            onClick={() => void connectRemote()}
          >
            {testing ? "Testing..." : "Connect to Remote Server"}
          </button>
          {connection.mode === "remote" && (
            <button type="button" className="btn btn-secondary" onClick={resetLocal}>
              Switch Back to Local
            </button>
          )}
        </div>
      </section>

      {/* Hardware & Environment Diagnostics */}
      {doctor && (
        <div className="grid-2">
          <section className="panel">
            <h2>Hardware & Runtime</h2>
            <div className="kv-list">
              <div className="kv-row">
                <span className="muted">Actuator</span>
                <strong>{doctor.actuator}</strong>
              </div>
              <div className="kv-row">
                <span className="muted">Python</span>
                <strong>{doctor.python}</strong>
              </div>
              <div className="kv-row">
                <span className="muted">Accelerator</span>
                <strong>{(doctor.device || "cpu").toUpperCase()}</strong>
              </div>
              <div className="kv-row">
                <span className="muted">Host memory</span>
                <strong>
                  {doctor.host_memory_gib != null ? `${doctor.host_memory_gib} GiB` : "—"}
                </strong>
              </div>
              <div className="kv-row">
                <span className="muted">Jobs home</span>
                <code>{doctor.home}</code>
              </div>
            </div>
            {Array.isArray(doctor.gpus) && doctor.gpus.length > 0 && (
              <div className="stack-xs" style={{ marginTop: 12 }}>
                <span className="muted">Detected GPUs</span>
                {doctor.gpus.map((gpu) => (
                  <div key={gpu.id} className="kv-row">
                    <span>{gpu.name || gpu.id}</span>
                    <strong>{gpu.memory_gib != null ? `${gpu.memory_gib} GiB` : "—"}</strong>
                  </div>
                ))}
              </div>
            )}
          </section>

          <section className="panel">
            <h2>Engines & Disk</h2>
            <div className="kv-list">
              {Object.entries(doctor.engines || {}).map(([eng, reason]) => (
                <div key={eng} className="kv-row">
                  <span>{eng}</span>
                  <span className={`pill ${reason === null ? "pill-good" : "pill-neutral"}`}>
                    {reason === null ? "Ready" : "Unavailable"}
                  </span>
                </div>
              ))}
            </div>
            {Array.isArray(doctor.disk) && doctor.disk.length > 0 && (
              <div className="stack-xs" style={{ marginTop: 12 }}>
                <span className="muted">Free Disk Space</span>
                {doctor.disk.slice(0, 3).map((d) => (
                  <div key={d.path} className="kv-row">
                    <code className="truncate">{d.path}</code>
                    <strong>
                      {d.free_gib} / {d.total_gib} GiB
                    </strong>
                  </div>
                ))}
              </div>
            )}
            {doctor.quarantined_jobs && doctor.quarantined_jobs.length > 0 && (
              <div className="banner banner-warn" style={{ marginTop: 12 }}>
                {doctor.quarantined_jobs.length} corrupt job record(s) were safely quarantined into{" "}
                <code>corrupt/</code> on server boot.
              </div>
            )}
          </section>
        </div>
      )}

      {/* Hugging Face Hub Auth */}
      <section className="panel">
        <div className="panel-head">
          <h2>Hugging Face Account</h2>
          <span className={`pill ${hubStatus?.saved ? "pill-good" : "pill-neutral"}`}>
            {hubStatus?.saved ? `Signed in${hubStatus.name ? ` (${hubStatus.name})` : ""}` : "Not signed in"}
          </span>
        </div>
        <p className="muted">
          Required only for gated checkpoints (Llama, Gemma, Mistral) or pushing trained models to
          the Hub.
        </p>
        <div className="search-row">
          <input
            className="input"
            type="password"
            placeholder="hf_..."
            value={hfTokenInput}
            onChange={(e) => setHfTokenInput(e.target.value)}
          />
          <button type="button" className="btn btn-secondary" onClick={() => void saveHfToken()}>
            Save Token
          </button>
          {hubStatus?.saved && (
            <button type="button" className="btn btn-ghost" onClick={() => void signOutHf()}>
              Sign Out
            </button>
          )}
        </div>
        {hfMsg && <p className="muted">{hfMsg}</p>}
      </section>
    </div>
  );
}
