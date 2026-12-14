// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useState } from "react";
import { ActuatorClient, localConnection } from "../api";
import { installLabel } from "../components/AddonSheet";
import { machineName, memoryWords, processorNote } from "../components/Sidebar";
import { useApp } from "../context";
import { errorText, formatGib, productName, stripPaths } from "../strings";
import type { AddonInfo, DoctorReport, ServerConnection } from "../types";

interface ComputerViewProps {
  connection: ServerConnection;
  onChangeConnection: (next: ServerConnection) => void;
}

/** The add-on that installs each engine and tool the report lists, by what each add-on says it
 * installs (`GET /v0/addons`): the Training Engine is PyTorch, Transformers and TRL, the engine for
 * this computer (MLX on a Mac) and llama.cpp's export tools; the others are named for theirs. */
const INSTALLED_BY: Record<string, string> = {
  actuator: "engine",
  trl: "engine",
  mlx: "engine",
  "llama.cpp": "engine",
  gguf: "engine",
  unsloth: "unsloth",
  heretic: "heretic",
  "llm-compressor": "vllm-export",
  specforge: "speculative",
};

/** Where installing helps: MLX trains only on an Apple Silicon Mac, Unsloth and SpecForge only on an NVIDIA GPU. */
const ONLY_ON: Record<string, string> = { mlx: "mps", unsloth: "cuda", specforge: "cuda" };

interface Part {
  name: string;
  ready: boolean;
  /** Ready, Not ready, Installed or Not installed. */
  state: string;
  /** Why it is not ready, in the report's plain sentence for this computer (never the command line's). */
  reason: string | null;
  /** The add-on that installs it, where that is not installed and installing helps here; on the
   * first part it installs only, so one install is offered once. */
  addon: AddonInfo | null;
}

/** Each engine and tool in the report: an engine (and llama.cpp's GGUF tools) is ready where the
 * report gives no reason it is not, and shows the report's plain sentence where it is not; another
 * tool is installed where the report gives where it was found. */
function parts(doctor: DoctorReport, addons: AddonInfo[], allowAbliteration: boolean): Part[] {
  const lockedAddon = (name: string) => {
    const addon = addons.find((a) => a.name === INSTALLED_BY[name]);
    return Boolean(addon?.locked || (INSTALLED_BY[name] === "heretic" && !allowAbliteration));
  };
  const installer = (name: string, ready: boolean) => {
    if (ready || (ONLY_ON[name] && doctor.device !== ONLY_ON[name])) return null;
    const addon = addons.find((a) => a.name === INSTALLED_BY[name]);
    if (!addon || addon.installed || addon.available === false || lockedAddon(name)) return null;
    return addon;
  };
  const engines = Object.entries(doctor.engines || {}).map(([name, part]) => {
    const ready = part.reason === null;
    return {
      name,
      ready,
      state: ready ? "Ready" : "Not ready",
      reason: ready ? null : part.plain ?? null,
      addon: installer(name, ready),
    };
  });
  const tools = Object.entries(doctor.tools || {}).flatMap(([name, value]) => {
    const part = name === "gguf" && value && typeof value === "object" ? value : null;
    const ready = name === "gguf" ? !part?.reason : Boolean(value);
    const locked = lockedAddon(name);
    if (locked && !ready) return [];
    return [{
      name,
      ready: locked ? false : ready,
      state: locked
        ? "Locked in Settings"
        : name === "gguf"
          ? (ready ? "Ready" : "Not ready")
          : ready
            ? "Installed"
            : "Not installed",
      reason: locked
        ? "Enable Allow Refusal Removal in Settings → For Experts to use it."
        : !ready && part
          ? part.plain ?? null
          : null,
      addon: installer(name, ready),
    }];
  });
  const offered = new Set<string>();
  return [...engines, ...tools].map((part) => {
    if (!part.addon || offered.has(part.addon.name)) return { ...part, addon: null };
    offered.add(part.addon.name);
    return part;
  });
}

/** This Computer: the server's report on the machine, Check Again, and training on another computer. */
export function ComputerView({ connection, onChangeConnection }: ComputerViewProps) {
  const { doctor, refreshDoctor, connected, settings, addons, requestAddon } = useApp();
  const [url, setUrl] = useState(connection.mode === "remote" ? connection.baseUrl : "");
  const [token, setToken] = useState(connection.mode === "remote" ? connection.token : "");
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [rechecking, setRechecking] = useState(false);

  const connect = async () => {
    const next: ServerConnection = { mode: "remote", baseUrl: url.trim().replace(/\/+$/, ""), token: token.trim() };
    setChecking(true);
    setError(null);
    try {
      await new ActuatorClient(next).version();
      onChangeConnection(next);
    } catch (err) {
      setError(`Actuator at that address did not answer: ${errorText(err)}`);
    } finally {
      setChecking(false);
    }
  };

  const memory = memoryWords(doctor);
  const name = machineName(doctor);
  const offline = settings?.offline.value ?? doctor?.hub?.offline ?? null;

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>This Computer</h1>
          <p className="subline">{connection.mode === "remote" ? `Training on ${connection.baseUrl}` : "What Actuator reports about the computer it trains on."}</p>
        </div>
        <button
          type="button"
          className="btn"
          disabled={rechecking}
          onClick={() => {
            setRechecking(true);
            refreshDoctor(true);
            setTimeout(() => setRechecking(false), 1500);
          }}
        >
          {rechecking ? "Checking…" : "Check Again"}
        </button>
      </header>

      {!doctor ? (
        <div className="empty-card">{connected ? "Reading the report…" : "Actuator is not answering."}</div>
      ) : (
        <>
          {processorNote(doctor) && (
            <div className="banner banner-warn" role="note">
              {processorNote(doctor)}
            </div>
          )}
          <div className="group">
            <div className="g-row">
              <span className="g-label">Trains on</span>
              <span className="g-val">{name ?? "Not reported"}</span>
            </div>
            {memory && (
              <div className="g-row">
                <span className="g-label">Memory</span>
                <span className="g-val">{memory}</span>
              </div>
            )}
            {(doctor.gpus || []).length > 1 &&
              doctor.gpus.map((g) => (
                <div key={g.id} className="g-row">
                  <span className="g-label">Card {g.id}</span>
                  <span className="g-val">
                    {g.name ?? "Graphics card"}
                    {g.memory_gib != null ? ` · ${formatGib(g.memory_gib)}` : ""}
                  </span>
                </div>
              ))}
            {(doctor.disk || []).slice(0, 1).map((d) => (
              <div key={d.path} className="g-row">
                <span className="g-label">Free space</span>
                <span className="g-val">
                  {formatGib(d.free_gib)} of {formatGib(d.total_gib)}
                </span>
              </div>
            ))}
            {offline !== null && (
              <div className="g-row">
                <span className="g-label">Offline</span>
                <span className="g-val">{offline ? "On: nothing is downloaded" : "Off"}</span>
              </div>
            )}
            <div className="g-row">
              <span className="g-label">Actuator</span>
              <span className="g-val">{doctor.actuator}</span>
            </div>
          </div>

          <h2 className="settings-title">Engines and Tools</h2>
          <div className="group">
            {parts(doctor, addons, settings?.allow_abliteration?.value === true).map((p) => (
              <div key={p.name} className="g-row">
                <span className="g-label">{productName(p.name)}</span>
                <div>
                  <span className={`g-val ${p.ready ? "tone-good" : ""}`}>{p.state}</span>
                  {p.reason && <div className="g-meta">{p.reason}</div>}
                </div>
                <div className="g-actions">
                  {p.addon && (
                    <button type="button" className="btn btn-sm" onClick={() => requestAddon(p.addon!.name)}>
                      {installLabel(p.addon)}
                    </button>
                  )}
                </div>
              </div>
            ))}
            <div className="g-row">
              <span className="g-label">Python</span>
              <span className="g-val">{doctor.python}</span>
            </div>
            <div className="g-row">
              <span className="g-label">System</span>
              <span className="g-val">{doctor.platform}</span>
            </div>
          </div>

          {doctor.quarantined_jobs && doctor.quarantined_jobs.length > 0 && (
            <section className="panel">
              <div className="panel-head">
                <h2>Records Set Aside</h2>
              </div>
              <p className="muted">These job records could not be read, so Actuator moved them aside instead of listing them.</p>
              <ul className="plain-list">
                {doctor.quarantined_jobs.map((q) => (
                  <li key={q.id}>{stripPaths(q.reason)}</li>
                ))}
              </ul>
            </section>
          )}
        </>
      )}

      <section className="panel" id="remote">
        <div className="panel-head">
          <h2>Train on Another Computer</h2>
          <span className="muted">Run `actuator serve` there, then connect with its address and key.</span>
        </div>
        <div className="group">
          <div className="g-row">
            <label className="g-label" htmlFor="remote-url">
              Address
            </label>
            <input id="remote-url" className="input mono" spellCheck={false} placeholder="http://host:8765" value={url} onChange={(e) => setUrl(e.target.value)} />
          </div>
          <div className="g-row">
            <label className="g-label" htmlFor="remote-token">
              Key
            </label>
            <input id="remote-token" className="input mono" type="password" autoComplete="off" value={token} onChange={(e) => setToken(e.target.value)} />
          </div>
          <div className="g-row">
            <span className="g-label" />
            <div className="row-actions">
              <button type="button" className="btn btn-primary" disabled={checking || !/^https?:\/\/.+/.test(url.trim())} onClick={connect}>
                {checking ? "Connecting…" : "Connect"}
              </button>
              {connection.mode === "remote" && (
                <button type="button" className="btn" onClick={() => onChangeConnection(localConnection())}>
                  Use This Computer
                </button>
              )}
            </div>
          </div>
        </div>
        {error && <div className="banner banner-bad">{error}</div>}
      </section>
    </div>
  );
}
