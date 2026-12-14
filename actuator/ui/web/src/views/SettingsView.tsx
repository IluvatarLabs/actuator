// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useState } from "react";
import { useApp } from "../context";
import { CopyButton } from "../chat/Markdown";
import { PathAction } from "../components/PathAction";
import { canInvoke, chooseFolder, desktop, invoke, onShellEvent, openExternal } from "../desktop";
import { Failure } from "../components/Refusal";
import { errorText, formatBytes, plural } from "../strings";
import type { CacheReport, McpConfigResponse, ProvidersClisResponse, SettingState, UpdateCheck } from "../types";

const LATEST_RELEASE_API = "https://api.github.com/repos/IluvatarLabs/actuator/releases/latest";
const LATEST_RELEASE_PAGE = "https://github.com/IluvatarLabs/actuator/releases/latest";

type PreId = { kind: "num"; value: number } | { kind: "alpha"; value: string };
interface ParsedVersion {
  core: number[];
  pre: PreId[];
}

function stripVPrefix(raw: string): string {
  return raw.trim().replace(/^[vV]/, "");
}

function parseVersion(raw: string): ParsedVersion | null {
  const trimmed = stripVPrefix(raw);
  if (!trimmed) return null;
  const plusIdx = trimmed.indexOf("+");
  const withoutBuild = plusIdx >= 0 ? trimmed.slice(0, plusIdx) : trimmed;
  const dashIdx = withoutBuild.indexOf("-");
  const coreStr = dashIdx >= 0 ? withoutBuild.slice(0, dashIdx) : withoutBuild;
  const preStr = dashIdx >= 0 ? withoutBuild.slice(dashIdx + 1) : null;

  const coreParts = coreStr.split(".");
  if (coreParts.length === 0) return null;
  const core: number[] = [];
  for (const part of coreParts) {
    if (!/^\d+$/.test(part)) return null;
    const n = Number(part);
    if (!Number.isSafeInteger(n)) return null;
    core.push(n);
  }

  const pre: PreId[] = [];
  if (preStr !== null) {
    if (preStr === "") return null;
    for (const id of preStr.split(".")) {
      if (!id) return null;
      if (/^\d+$/.test(id)) {
        const n = Number(id);
        if (!Number.isSafeInteger(n)) return null;
        pre.push({ kind: "num", value: n });
      } else {
        pre.push({ kind: "alpha", value: id });
      }
    }
  }
  return { core, pre };
}

function compareVersions(a: ParsedVersion, b: ParsedVersion): number {
  const len = Math.max(a.core.length, b.core.length);
  for (let i = 0; i < len; i += 1) {
    const av = a.core[i] ?? 0;
    const bv = b.core[i] ?? 0;
    if (av !== bv) return av > bv ? 1 : -1;
  }
  // SemVer 2.0.0 section 11.3: a release has higher precedence than a pre-release.
  if (a.pre.length === 0 && b.pre.length === 0) return 0;
  if (a.pre.length === 0) return 1;
  if (b.pre.length === 0) return -1;
  const preLen = Math.min(a.pre.length, b.pre.length);
  for (let i = 0; i < preLen; i += 1) {
    const pa = a.pre[i];
    const pb = b.pre[i];
    if (pa.kind === "num" && pb.kind === "num") {
      if (pa.value !== pb.value) return pa.value > pb.value ? 1 : -1;
    } else if (pa.kind === "alpha" && pb.kind === "alpha") {
      if (pa.value !== pb.value) return pa.value > pb.value ? 1 : -1;
    } else {
      // SemVer 2.0.0 section 11.4.3: numeric identifiers always have lower precedence.
      return pa.kind === "num" ? -1 : 1;
    }
  }
  return a.pre.length - b.pre.length;
}

function isNewerVersion(latest: string, current: string): boolean {
  const a = parseVersion(latest);
  const b = parseVersion(current);
  if (!a || !b) return false;
  return compareVersions(a, b) > 0;
}

interface SettingsViewProps {
  everySetting: boolean;
  onEverySetting: (on: boolean) => void;
  /** Connected to a server on another computer: its folders are there, so nothing is picked here. */
  remote: boolean;
}

type Folder = "models_folder" | "runs_folder";

function setByWords(setBy: string): string {
  if (setBy === "--root") return "Chosen when Actuator was started, so it can't be changed here.";
  if (setBy === "--mcp") return "Turned on when Actuator was started, so it can't be changed here.";
  return "Set in the environment where Actuator was started, so it can't be changed here.";
}

/** Settings screen: Hugging Face, Offline mode, Storage folders, Show Every Setting, and About. */
export function SettingsView({ everySetting, onEverySetting, remote }: SettingsViewProps) {
  // `usable`: asked again once an add-on can be used (the engine brings Hugging Face's library).
  const { client, doctor, refreshDoctor, settings, refreshSettings, refreshAddons, jobs, projects, usable, ask } = useApp();
  const [hub, setHub] = useState<{ saved: boolean; name: string | null } | null>(null);
  // A refusal (Hugging Face's library not installed yet) offers what installs it.
  const [hubError, setHubError] = useState<unknown>(null);
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [cache, setCache] = useState<CacheReport | null>(null);
  const [version, setVersion] = useState<{ actuator: string; api: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [offlineError, setOfflineError] = useState<unknown>(null);
  const [abliterationError, setAbliterationError] = useState<unknown>(null);
  const [vocabTrimError, setVocabTrimError] = useState<unknown>(null);
  const [mcpError, setMcpError] = useState<unknown>(null);
  const [mcpConfig, setMcpConfig] = useState<McpConfigResponse | null>(null);
  const [mcpConfigError, setMcpConfigError] = useState<unknown>(null);
  const [restarting, setRestarting] = useState(false);
  const [checkingUpdate, setCheckingUpdate] = useState(false);
  const [updateCheck, setUpdateCheck] = useState<UpdateCheck | null>(null);
  const [providers, setProviders] = useState<ProvidersClisResponse | null>(null);

  useEffect(() => {
    let live = true;
    client.hubToken().then(
      (h) => live && (setHub(h), setHubError(null)),
      (err) => live && setHubError(err),
    );
    client.cache().then(
      (c) => live && setCache(c),
      () => {},
    );
    client.version().then(
      (v) => live && setVersion(v),
      () => {},
    );
    client.providersClis().then(
      (p) => live && setProviders(p),
      () => {},
    );
    refreshSettings();
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [client, refreshSettings, usable]);

  const signIn = async () => {
    setBusy(true);
    setHubError(null);
    try {
      setHub(await client.saveHubToken(token.trim()));
      setToken("");
      refreshDoctor(true);
    } catch (err) {
      setHubError(err);
    } finally {
      setBusy(false);
    }
  };
  const signOut = async () => {
    setBusy(true);
    try {
      await client.deleteHubToken();
      setHub({ saved: false, name: null });
      refreshDoctor(true);
    } catch (err) {
      setHubError(err);
    } finally {
      setBusy(false);
    }
  };

  const offline = settings?.offline ?? null;
  const setOffline = (on: boolean) => {
    setOfflineError(null);
    client.saveSettings({ offline: on }).then(
      () => refreshSettings(),
      (err) => setOfflineError(err),
    );
  };

  const allowAbliteration = settings?.allow_abliteration ?? null;
  const saveAbliteration = (on: boolean) => {
    setAbliterationError(null);
    client.saveSettings({ allow_abliteration: on }).then(
      () => {
        refreshSettings();
        refreshAddons();
      },
      (err) => setAbliterationError(err),
    );
  };
  const toggleAbliteration = (on: boolean) => {
    if (!on) {
      saveAbliteration(false);
      return;
    }
    ask({
      title: "Enable Refusal Removal?",
      message:
        "Refusal removal (abliteration) modifies a model's weights to remove built-in safety refusals, which can cause it to generate harmful or unsafe outputs. It is intended only for authorized research and testing where you take full responsibility. Are you sure you want to do this?",
      confirm: "Yes, Enable Refusal Removal",
      cancel: "Cancel",
      danger: true,
      run: () => saveAbliteration(true),
    });
  };

  const allowVocabTrim = settings?.allow_vocab_trim ?? null;
  const saveVocabTrim = (on: boolean) => {
    setVocabTrimError(null);
    client.saveSettings({ allow_vocab_trim: on }).then(
      () => refreshSettings(),
      (err) => setVocabTrimError(err),
    );
  };
  const toggleVocabTrim = (on: boolean) => {
    if (!on) {
      saveVocabTrim(false);
      return;
    }
    ask({
      title: "Enable Vocabulary Trimming?",
      message:
        "Vocabulary trimming drops words your examples never use to make a smaller file. Because removed words are cut from the model's vocabulary, the model can no longer output those words on unrelated topics. Enable this only for narrow, domain-specific deployments.",
      confirm: "Enable Vocabulary Trimming",
      cancel: "Cancel",
      run: () => saveVocabTrim(true),
    });
  };

  const allowMcp = settings?.allow_mcp ?? null;
  const mcpChecked = allowMcp ? (allowMcp.set_by ? allowMcp.value : (allowMcp.saved ?? allowMcp.value)) : false;
  const saveMcp = (on: boolean) => {
    setMcpError(null);
    client.saveSettings({ allow_mcp: on }).then(
      () => refreshSettings(),
      (err) => setMcpError(err),
    );
  };
  // How an assistant connects (`actuator mcp`, which finds this server itself), asked again when
  // the switch changes; it holds no key and no port.
  useEffect(() => {
    let live = true;
    client.request<McpConfigResponse>("/v0/mcp/config").then(
      (cfg) => live && (setMcpConfig(cfg), setMcpConfigError(null)),
      (err) => live && (setMcpConfig(null), setMcpConfigError(err)),
    );
    return () => {
      live = false;
    };
  }, [client, allowMcp?.value, mcpChecked]);

  const isOffline = Boolean(offline?.value ?? doctor?.hub?.offline);
  const currentVersion = desktop?.version ?? version?.actuator ?? doctor?.actuator ?? "";
  const checkForUpdates = async () => {
    setCheckingUpdate(true);
    setUpdateCheck(null);
    try {
      if (canInvoke()) {
        const res = await invoke<UpdateCheck>("check_for_update");
        setUpdateCheck(res);
      } else {
        const resp = await fetch(LATEST_RELEASE_API, {
          headers: { Accept: "application/vnd.github+json" },
        });
        if (!resp.ok) {
          setUpdateCheck({
            current: currentVersion,
            latest: null,
            update_available: false,
            url: null,
            error: `Could not check for updates (${resp.status}).`,
          });
          return;
        }
        const data = (await resp.json()) as { tag_name?: unknown; html_url?: unknown };
        const tagName = typeof data.tag_name === "string" ? data.tag_name.trim() : "";
        if (!tagName) {
          setUpdateCheck({
            current: currentVersion,
            latest: null,
            update_available: false,
            url: null,
            error: "The latest release on GitHub did not include a version tag.",
          });
          return;
        }
        const latest = stripVPrefix(tagName);
        if (!parseVersion(latest)) {
          setUpdateCheck({
            current: currentVersion,
            latest: null,
            update_available: false,
            url: null,
            error: `The latest release tag (${tagName}) is not a valid version number.`,
          });
          return;
        }
        const rawUrl = typeof data.html_url === "string" ? data.html_url.trim() : "";
        const url = rawUrl.startsWith("https://") ? rawUrl : LATEST_RELEASE_PAGE;
        setUpdateCheck({
          current: currentVersion,
          latest,
          update_available: Boolean(currentVersion && isNewerVersion(latest, currentVersion)),
          url,
          error: null,
        });
      }
    } catch (err) {
      setUpdateCheck({
        current: currentVersion,
        latest: null,
        update_available: false,
        url: null,
        error: errorText(err),
      });
    } finally {
      setCheckingUpdate(false);
    }
  };
  const updateUrl = updateCheck?.url && /^https:\/\//.test(updateCheck.url) ? updateCheck.url : null;

  const pending = Boolean(settings && (settings.offline.pending || settings.models_folder.pending || settings.runs_folder.pending));
  const missing = Boolean(settings && (settings.models_folder.missing || settings.runs_folder.missing));
  // What a restart does: applies the changes, or picks up a folder whose drive is connected again.
  const when = pending ? "Your changes take effect when Actuator restarts" : "Once its drive is connected, restart Actuator to use the folder";
  const running = jobs.some((j) => j.status === "running" || j.status === "queued");
  const restart = () => {
    setRestarting(true);
    setError(null);
    invoke("restart_backend").catch((err) => {
      setRestarting(false);
      setError(errorText(err));
    });
  };
  // A restart ends when the shell says the server is up again, or that it could not start (its
  // banner then offers Try Again): the button works again, and the settings are read from the
  // restarted server (from a new address too, as the client changes with it).
  useEffect(() => {
    if (!restarting) return;
    const offs = [
      onShellEvent("actuator:server-ready", () => {
        setRestarting(false);
        refreshSettings();
      }),
      onShellEvent("actuator:bootstrap", (detail) => {
        const b = (detail || {}) as { stage?: string; error?: string | null };
        if (b.error || b.stage === "error") setRestarting(false);
      }),
    ];
    return () => offs.forEach((off) => off());
  }, [restarting, refreshSettings]);

  const models = cache?.models ?? null;
  const consequence: Record<Folder, (old: string) => string> = {
    models_folder: (old) =>
      models === null
        ? `What is downloaded in ${old} stays there; nothing is moved.`
        : models.length === 0
          ? `Nothing is moved; ${old} holds no downloaded models.`
          : `The ${plural(models.length, "downloaded model")} in ${old} (${formatBytes(cache?.size_bytes)}) stay there, and a run that needs one downloads it again into the new folder.`,
    runs_folder: (old) =>
      projects.length === 0
        ? `Nothing is moved; ${old} keeps what it holds.`
        : `Your ${plural(projects.length, "project")} stay in ${old}, untouched, and come back if you choose that folder again.`,
  };

  return (
    <div className="view view-narrow">
      <header className="view-head">
        <div>
          <h1>Settings</h1>
        </div>
      </header>
      {error && <div className="banner banner-bad">{error}</div>}

      <h2 className="settings-title">Hugging Face</h2>
      <div className="group">
        {hub?.saved ? (
          <div className="g-row">
            <span className="g-label">Signed in</span>
            <span className="g-val">{hub.name ?? "Yes"}</span>
            <button type="button" className="btn btn-sm" disabled={busy} onClick={signOut}>
              Sign Out
            </button>
          </div>
        ) : (
          <div className="g-row">
            <label className="g-label" htmlFor="hf-token">
              Access token
            </label>
            <input id="hf-token" className="input mono" type="password" autoComplete="off" placeholder="hf_…" value={token} onChange={(e) => setToken(e.target.value)} />
            <button type="button" className="btn btn-sm" disabled={busy || !token.trim()} onClick={signIn}>
              Sign In
            </button>
          </div>
        )}
        <div className="g-row">
          <label className="g-label" htmlFor="offline">
            Offline
          </label>
          <div>
            {offline ? (
              <input
                id="offline"
                type="checkbox"
                role="switch"
                className="switch"
                checked={offline.set_by ? offline.value : (offline.saved ?? false)}
                disabled={Boolean(offline.set_by)}
                onChange={(e) => setOffline(e.target.checked)}
              />
            ) : (
              <span className="g-val">Not reported by this version of Actuator</span>
            )}
            <div className="g-meta">
              {offline?.set_by ? (
                <>
                  {setByWords(offline.set_by)}
                  {everySetting && <code className="flag">{offline.set_by}</code>}
                </>
              ) : offline?.pending ? (
                "Takes effect when Actuator restarts."
              ) : (
                "Nothing is downloaded: only models and examples already on this computer are used."
              )}
            </div>
          </div>
        </div>
      </div>
      {hubError !== null && <Failure error={hubError} where={{ failed: "Can't sign in to Hugging Face" }} />}
      {offlineError !== null && <Failure error={offlineError} where={{ failed: "Can't change Offline" }} />}

      <h2 className="settings-title">Storage</h2>
      <div className="group">
        <FolderRow
          name="models_folder"
          label="Downloaded models"
          title="Choose where downloaded models are kept"
          setting={settings?.models_folder ?? null}
          free={cache?.disks.downloads.free_bytes}
          consequence={consequence.models_folder}
          remote={remote}
          everySetting={everySetting}
          onSaved={refreshSettings}
          onError={setError}
        />
        <FolderRow
          name="runs_folder"
          label="Projects and runs"
          title="Choose where projects and runs are kept"
          setting={settings?.runs_folder ?? null}
          free={cache?.disks.jobs.free_bytes}
          consequence={consequence.runs_folder}
          remote={remote}
          everySetting={everySetting}
          onSaved={refreshSettings}
          onError={setError}
        />
      </div>
      {(pending || missing) && (
        <div className="banner banner-warn banner-row">
          <span>
            {remote
              ? `${when.replace("Actuator", "Actuator on that computer")}.`
              : !canInvoke()
                ? `${when}: stop it where it runs (Ctrl-C), then start it again.`
                : running
                  ? `${when}. A run is going on; restart once it has ended.`
                  : `${when}.`}
          </span>
          <span className="spacer" />
          {!remote && canInvoke() && (
            <button type="button" className="btn btn-sm" disabled={running || restarting} onClick={restart}>
              {restarting ? "Restarting…" : "Restart Now"}
            </button>
          )}
        </div>
      )}

      <h2 className="settings-title">Judges &amp; Providers</h2>
      <div className="group">
        <div className="g-row is-top">
          <span className="g-label">Local CLIs</span>
          <div>
            {providers ? (
              providers.clis.length > 0 ? (
                <div className="stack-sm">
                  {providers.clis.map((cli) => {
                    const installed = cli.installed ?? cli.available;
                    const usable = cli.usable ?? (installed && cli.isolated === true);
                    const badgeClass = !installed
                      ? "badge-neutral"
                      : usable && cli.isolated !== false
                        ? "v3-badge-good"
                        : "v3-badge-warn";
                    const badgeText = !installed
                      ? "Not found"
                      : usable
                        ? cli.isolated === false
                          ? "Enabled (unisolated)"
                          : "Ready"
                        : "Requires ACTUATOR_ALLOW_UNISOLATED_CLI=1";
                    return (
                      <div key={cli.id} style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                        <strong>{cli.name}</strong>
                        <code className="flag">{cli.spec}</code>
                        <span className={`badge ${badgeClass}`} title={cli.isolation_note ?? undefined}>
                          {badgeText}
                        </span>
                        {installed && !usable && cli.isolation_note && (
                          <span className="g-meta">{cli.isolation_note}</span>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <span className="g-val muted">No local subscription CLIs detected on PATH.</span>
              )
            ) : (
              <span className="g-val muted">Checking installed CLIs…</span>
            )}
            <div className="g-meta">
              Use installed local CLI subscriptions (such as Claude, Codex, Antigravity, or Gemini) headlessly as a judge or teacher without extra API billing.
            </div>
          </div>
        </div>
        <div className="g-row is-top">
          <span className="g-label">Local judge models</span>
          <div>
            <div className="stack-sm">
              {(providers?.local_models ?? []).map((m) => (
                <div key={m.id} style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                  <span>{m.name}</span>
                  <code className="flag">{m.spec}</code>
                </div>
              ))}
            </div>
            <div className="g-meta">Runs completely offline on your GPU or Apple Silicon Mac.</div>
          </div>
        </div>
        <div className="g-row is-top">
          <span className="g-label">BYO API keys</span>
          <div>
            <div className="stack-sm">
              {(providers?.api_providers ?? []).map((p) => (
                <div key={p.id} style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                  <span>{p.name}</span>
                  <code className="flag">{p.env_var}</code>
                  <span className={`badge ${p.configured ? "v3-badge-good" : "badge-neutral"}`}>
                    {p.configured ? "Configured" : "Not set"}
                  </span>
                </div>
              ))}
            </div>
            <div className="g-meta">Read from your environment when started; keys are never displayed or stored by Actuator.</div>
          </div>
        </div>
      </div>

      <h2 className="settings-title">For Experts</h2>
      <div className="group">
        <div className="g-row">
          <label className="g-label" htmlFor="every-setting">
            Show Every Setting
          </label>
          <div>
            <input id="every-setting" type="checkbox" role="switch" className="switch" checked={everySetting} onChange={(e) => onEverySetting(e.target.checked)} />
            <div className="g-meta">Adds each setting's flag, and the command under each button that starts something. Nothing moves.</div>
          </div>
        </div>
        <div className="g-row">
          <label className="g-label" htmlFor="allow-abliteration">
            Allow Refusal Removal (Abliteration)
          </label>
          <div>
            {allowAbliteration ? (
              <input
                id="allow-abliteration"
                type="checkbox"
                role="switch"
                className="switch"
                checked={allowAbliteration.set_by ? allowAbliteration.value : (allowAbliteration.saved ?? allowAbliteration.value)}
                disabled={Boolean(allowAbliteration.set_by)}
                onChange={(e) => toggleAbliteration(e.target.checked)}
              />
            ) : (
              <span className="g-val">Not reported by this version of Actuator</span>
            )}
            <div className="g-meta">
              {allowAbliteration?.set_by ? (
                <>
                  {setByWords(allowAbliteration.set_by)}
                  {everySetting && <code className="flag">{allowAbliteration.set_by}</code>}
                </>
              ) : (
                "Unlocks refusal removal (abliteration) and its add-on for authorized research and testing. Takes effect immediately."
              )}
            </div>
          </div>
        </div>
        <div className="g-row">
          <label className="g-label" htmlFor="allow-vocab-trim">
            Allow Vocabulary Trimming
          </label>
          <div>
            {allowVocabTrim ? (
              <input
                id="allow-vocab-trim"
                type="checkbox"
                role="switch"
                className="switch"
                checked={allowVocabTrim.set_by ? allowVocabTrim.value : (allowVocabTrim.saved ?? allowVocabTrim.value)}
                disabled={Boolean(allowVocabTrim.set_by)}
                onChange={(e) => toggleVocabTrim(e.target.checked)}
              />
            ) : (
              <span className="g-val">Not reported by this version of Actuator</span>
            )}
            <div className="g-meta">
              {allowVocabTrim?.set_by ? (
                <>
                  {setByWords(allowVocabTrim.set_by)}
                  {everySetting && <code className="flag">{allowVocabTrim.set_by}</code>}
                </>
              ) : (
                "Unlocks vocabulary trimming for exports and recipes. Trimming drops unused words to shrink the file, so the model can no longer output removed words on unrelated topics. Takes effect immediately."
              )}
            </div>
          </div>
        </div>
        <div className="g-row is-top">
          <label className="g-label" htmlFor="allow-mcp">
            Allow AI Coding Assistants on This Computer (MCP)
          </label>
          <div className="stack-sm">
            {allowMcp ? (
              <input
                id="allow-mcp"
                type="checkbox"
                role="switch"
                className="switch"
                checked={mcpChecked}
                disabled={Boolean(allowMcp.set_by)}
                onChange={(e) => saveMcp(e.target.checked)}
              />
            ) : (
              <span className="g-val">Not reported by this version of Actuator</span>
            )}
            <div className="g-meta">
              {allowMcp?.set_by ? (
                <>
                  {setByWords(allowMcp.set_by)}
                  {everySetting && <code className="flag">{allowMcp.set_by}</code>}
                </>
              ) : (
                "Lets an AI coding assistant on this computer, such as Claude Code or Codex, check setups, start and stop runs, and read their results here. It can't change settings, sign in or out, or delete anything. Takes effect immediately."
              )}
            </div>
            {mcpConfig && mcpConfig.enabled && (
              <div className="stack-sm">
                <div className="g-meta">
                  {remote
                    ? "To connect one, run its line on the computer Actuator runs on, in a terminal. It keeps working when Actuator restarts."
                    : "To connect one, run its line in a terminal once. It keeps working when Actuator restarts."}
                </div>
                {(
                  [
                    ["Claude Code", mcpConfig.setup.claude_code],
                    ["Codex", mcpConfig.setup.codex],
                  ] as const
                ).map(([name, line]) => (
                  <div key={name} className="stack-sm">
                    <div className="row-actions">
                      <span className="g-meta">{name}</span>
                      <span className="spacer" />
                      <CopyButton text={line} label="Copy" className="btn btn-sm" />
                    </div>
                    <pre className="code">{line}</pre>
                  </div>
                ))}
              </div>
            )}
            {mcpConfigError !== null && <Failure error={mcpConfigError} where={{ failed: "Can't show how to connect an assistant" }} />}
          </div>
        </div>
      </div>
      {abliterationError !== null && <Failure error={abliterationError} where={{ failed: "Can't change Allow Refusal Removal" }} />}
      {vocabTrimError !== null && <Failure error={vocabTrimError} where={{ failed: "Can't change Allow Vocabulary Trimming" }} />}
      {mcpError !== null && <Failure error={mcpError} where={{ failed: "Can't change Allow AI Coding Assistants on This Computer" }} />}

      <h2 className="settings-title">About</h2>
      <div className="group">
        <div className="g-row">
          <span className="g-label">Actuator</span>
          <span className="g-val">{version?.actuator ?? doctor?.actuator ?? "Not reported"}</span>
        </div>
        {desktop?.version && (
          <div className="g-row">
            <span className="g-label">App</span>
            <span className="g-val">{desktop.version}</span>
          </div>
        )}
        {version?.api && (
          <div className="g-row">
            <span className="g-label">Server interface</span>
            <span className="g-val">{version.api}</span>
          </div>
        )}
        <div className="g-row">
          <span className="g-label">Updates</span>
          <div>
            {updateCheck ? (
              updateCheck.error ? (
                <span className="g-val tone-bad">{updateCheck.error}</span>
              ) : updateCheck.update_available && updateCheck.latest ? (
                <span className="g-val">
                  Version {updateCheck.latest} is available
                  {updateUrl && (
                    <>
                      {" · "}
                      <a
                        className="link"
                        href={updateUrl}
                        target="_blank"
                        rel="noreferrer noopener"
                        onClick={(e) => {
                          if (!canInvoke()) return;
                          e.preventDefault();
                          void openExternal(updateUrl).catch((err) => setError(errorText(err)));
                        }}
                      >
                        View release
                      </a>
                    </>
                  )}
                </span>
              ) : (
                <span className="g-val tone-good">Up to date{updateCheck.current ? ` (${updateCheck.current})` : ""}</span>
              )
            ) : (
              <span className="g-val muted">{isOffline ? "Turn Offline off to check for updates." : "Check GitHub for newer releases."}</span>
            )}
          </div>
          <div className="g-actions">
            <button type="button" className="btn btn-sm" disabled={checkingUpdate || isOffline} onClick={() => void checkForUpdates()}>
              {checkingUpdate ? "Checking…" : "Check for Updates"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

interface FolderRowProps {
  name: Folder;
  label: string;
  title: string;
  setting: SettingState<string> | null;
  free: number | undefined;
  consequence: (old: string) => string;
  remote: boolean;
  everySetting: boolean;
  onSaved: () => void;
  onError: (message: string) => void;
}

/** A storage folder: typed or chosen with the system picker, applied only after explaining what
 * happens to the contents of the current folder. */
function FolderRow({ name, label, title, setting, free, consequence, remote, everySetting, onSaved, onError }: FolderRowProps) {
  const { client } = useApp();
  const chosen = setting ? (setting.set_by ? setting.value : (setting.saved ?? setting.value)) : "";
  const [typed, setTyped] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [refused, setRefused] = useState<unknown>(null);
  const field = typed ?? chosen;
  const changing = typed !== null && typed.trim() !== "" && typed.trim() !== chosen;
  const id = `folder-${name}`;
  const meta = setting?.set_by ? (
    <>
      {setByWords(setting.set_by)}
      {everySetting && <code className="flag">{setting.set_by}</code>}
    </>
  ) : setting?.missing ? (
    `Not there now, so ${setting.value} is used until its drive is connected and Actuator restarts.`
  ) : setting?.pending ? (
    setting.saved == null ? (
      `The default folder is used once Actuator restarts; nothing is moved. Until then: ${setting.value}.`
    ) : (
      `Takes effect when Actuator restarts. Until then: ${setting.value}.`
    )
  ) : free != null ? (
    `${formatBytes(free)} free`
  ) : null;

  const choose = () => {
    chooseFolder(title, chosen || undefined).then(
      (picked) => {
        if (picked) {
          setRefused(null);
          setTyped(picked);
        }
      },
      (err) => onError(errorText(err)),
    );
  };
  // A folder the person chose can be put back to the default in one action (`null` is the default).
  const save = (folder: string | null) => {
    setSaving(true);
    setRefused(null);
    client.saveSettings({ [name]: folder }).then(
      () => {
        setSaving(false);
        setTyped(null);
        onSaved();
      },
      (err) => {
        setSaving(false);
        setRefused(err);
      },
    );
  };
  const canReset = Boolean(setting && !setting.set_by && setting.saved != null);

  return (
    <div className="g-row is-top">
      <label className="g-label" htmlFor={id}>
        {label}
      </label>
      <div className="stack-sm">
        <input
          id={id}
          className="input mono"
          spellCheck={false}
          value={field}
          readOnly={!setting || Boolean(setting.set_by)}
          placeholder={setting ? undefined : "Not reported by this version of Actuator"}
          onChange={(e) => {
            setRefused(null);
            setTyped(e.target.value);
          }}
          onKeyDown={(e) => {
            if (e.key === "Escape") setTyped(null);
          }}
        />
        {meta && <div className="g-meta">{meta}</div>}
        {refused !== null && !changing && <Failure error={refused} where={{ failed: "Can't use the default folder" }} />}
        {changing && (
          <div className="folder-confirm">
            <p>
              {consequence(setting?.value ?? chosen)} This takes effect when Actuator restarts.
            </p>
            {refused !== null && <Failure error={refused} where={{ failed: "Can't use this folder" }} />}
            <div className="row-actions">
              <button type="button" className="btn btn-sm" onClick={() => (setTyped(null), setRefused(null))}>
                Cancel
              </button>
              <button type="button" className="btn btn-sm btn-primary" disabled={saving} onClick={() => typed && save(typed.trim())}>
                {saving ? "Saving…" : "Use This Folder"}
              </button>
            </div>
          </div>
        )}
      </div>
      <div className="g-actions">
        {canInvoke() && !remote && setting && !setting.set_by && (
          <button type="button" className="btn btn-sm" onClick={choose}>
            Choose…
          </button>
        )}
        {canReset && (
          <button type="button" className="btn btn-sm" disabled={saving} onClick={() => (setTyped(null), save(null))}>
            Use Default
          </button>
        )}
        {setting?.value && <PathAction path={setting.value} pathShown onError={onError} />}
      </div>
    </div>
  );
}
