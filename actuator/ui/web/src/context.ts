// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { createContext, useContext, useEffect, useRef } from "react";
import type { ActuatorClient } from "./api";
import type { Where } from "./components/Refusal";
import type { ConfirmRequest } from "./components/Sheet";
import type {
  AddonInfo,
  BuiltinEnvironment,
  DoctorReport,
  JobSummary,
  ModelsResponse,
  Place,
  ProjectSummary,
  RecipeListing,
  SettingsState,
  SetupDraft,
  TrainOption,
} from "./types";

/** The shown view's primary action: the toolbar's trailing button, ⌘↵ and the Run menu's Start. */
export interface PrimaryAction {
  label: string;
  run: () => void;
  /** Why it cannot run now; the button shows disabled with this as its help. */
  blocked: string | null;
}

/** What every view reads: the server's lists, the person's view options, and where to go. */
export interface AppValue {
  client: ActuatorClient;
  connected: boolean;
  jobs: JobSummary[];
  projects: ProjectSummary[];
  doctor: DoctorReport | null;
  catalog: ModelsResponse | null;
  recipes: RecipeListing | null;
  addons: AddonInfo[];
  /** Each add-on that can be used now, and whether it is wholly installed, as one value: every
   * request an add-on's absence can refuse lists it among what it depends on, so a screen moves
   * on as soon as an add-on becomes usable (the engine's `ready`), and again once it is whole. */
  usable: string;
  /** The server's settings; null while not known (not loaded, or the server does not list them). */
  options: TrainOption[] | null;
  /** The built-in environments a run learns in; null while not known. */
  environments: BuiltinEnvironment[] | null;
  /** Show Every Setting adds flags and commands; it moves nothing. */
  everySetting: boolean;
  go: (place: Place) => void;
  openRun: (job: JobSummary) => void;
  upsertJob: (job: JobSummary) => void;
  ask: (request: ConfirmRequest) => void;
  requestAddon: (name: string) => void;
  /** Opens the training engine's install. */
  installEngine: () => void;
  /** A new training draft (Train Again, a dropped file, Examples' Train on These); asks before
   * throwing away what the person typed. */
  startDraft: (draft: SetupDraft) => void;
  trainAgain: (job: JobSummary, change?: (draft: SetupDraft) => SetupDraft) => void;
  /** Asks, then removes a run with what was made from it, or one export, push or judging alone;
   * `what` names it in the question (an export's label), else its run name. */
  removeRun: (job: JobSummary, what?: string) => void;
  openSettingInInspector: (name: string) => void;
  refreshAddons: () => void;
  refreshDoctor: (fresh?: boolean) => void;
  /** The person's settings (`GET /v0/settings`); null while not known. */
  settings: SettingsState | null;
  refreshSettings: () => void;
  setPrimary: (action: PrimaryAction | null) => void;
  /** A short notice at the bottom of the window. */
  say: (text: string, tone?: "bad" | "neutral") => void;
  /** A failed request where the page has no place of its own for it: its refusal at the bottom of
   * the window, kept until dismissed. */
  fail: (error: unknown, where: Where) => void;
}

export const AppContext = createContext<AppValue | null>(null);

export function useApp(): AppValue {
  const value = useContext(AppContext);
  if (!value) throw new Error("useApp outside the app");
  return value;
}

/** Register the shown view's primary action while it is shown; null when it cannot run now. */
export function usePrimary(label: string | null, run: () => void, blocked: string | null = null) {
  const { setPrimary } = useApp();
  const runRef = useRef(run);
  runRef.current = run;
  useEffect(() => {
    if (!label) {
      setPrimary(null);
      return;
    }
    setPrimary({ label, run: () => runRef.current(), blocked });
    return () => setPrimary(null);
  }, [label, blocked, setPrimary]);
}
