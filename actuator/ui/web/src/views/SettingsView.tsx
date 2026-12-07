// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useState } from "react";
import { useApp } from "../context";
import { PathAction } from "../components/PathAction";
import { canInvoke, chooseFolder, desktop, invoke, onShellEvent } from "../desktop";
import { Failure } from "../components/Refusal";
import { errorText, formatBytes, plural } from "../strings";
import type { CacheReport, SettingState } from "../types";

interface SettingsViewProps {
  everySetting: boolean;
  onEverySetting: (on: boolean) => void;
  /** Connected to a server on another computer: its folders are there, so nothing is picked here. */
  remote: boolean;
}

type Folder = "models_folder" | "runs_folder";

function setByWords(setBy: string): string {
  if (setBy === "--root") return "Chosen when Actuator was started, so it can't be changed here.";
  return "Set in the environment where Actuator was started, so it can't be changed here.";
}

/** Hugging Face, Offline, Storage folders, Show Every Setting, About (after LM Studio's and Ollama's settings). */
export function SettingsView({ everySetting, onEverySetting, remote }: SettingsViewProps) {
  // `usable`: asked again once an add-on can be used (the engine brings Hugging Face's library).
  const { client, doctor, refreshDoctor, settings, refreshSettings, jobs, projects, usable } = useApp();
  const [hub, setHub] = useState<{ saved: boolean; name: string | null } | null>(null);
  // A refusal (Hugging Face's library not installed yet) offers what installs it.
  const [hubError, setHubError] = useState<unknown>(null);
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [cache, setCache] = useState<CacheReport | null>(null);
  const [version, setVersion] = useState<{ actuator: string; api: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [offlineError, setOfflineError] = useState<unknown>(null);
  const [restarting, setRestarting] = useState(false);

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
      </div>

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

/** A storage folder: typed or chosen with the system's picker, applied only after the sentence
 * on what happens to what the folder in use holds (after Ollama's Model location and LM Studio's
 * Models Directory). */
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
