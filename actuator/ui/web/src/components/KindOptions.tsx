// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useState } from "react";
import { useApp } from "../context";
import { isSetting } from "../settings";
import { errorText, words } from "../strings";
import type { TrainOption } from "../types";
import { SettingControl } from "./SettingControl";

/** The settings the server lists for a kind of job other than training; only these names are sent. */
export function useKindOptions(kind: string | null): { options: TrainOption[] | null; error: string | null } {
  const { client } = useApp();
  const [state, setState] = useState<{ kind: string | null; options: TrainOption[] | null; error: string | null }>({
    kind: null,
    options: null,
    error: null,
  });
  useEffect(() => {
    if (!kind) return;
    let live = true;
    client.jobOptions(kind).then(
      (r) => live && setState({ kind, options: r.options || [], error: null }),
      (err) => live && setState({ kind, options: null, error: `Actuator did not list these settings: ${errorText(err)}` }),
    );
    return () => {
      live = false;
    };
  }, [client, kind]);
  return state.kind === kind ? { options: state.options, error: state.error } : { options: null, error: null };
}

interface KindOptionRowsProps {
  options: TrainOption[];
  values: Record<string, unknown>;
  onChange: (name: string, value: unknown) => void;
  /** Names a screen already shows its own way (the run, the model, the file). */
  skip?: string[];
}

/** Every listed setting as a row: its name in words, its control, and the server's help under it. */
export function KindOptionRows({ options, values, onChange, skip = [] }: KindOptionRowsProps) {
  const { everySetting } = useApp();
  const shown = options.filter((o) => isSetting(o) && !skip.includes(o.name));
  if (shown.length === 0) return null;
  return (
    <>
      {shown.map((opt) => (
        <div key={opt.name} className="g-row">
          <label className="g-label" htmlFor={`kind-opt-${opt.name}`}>
            {words(opt.name)}
          </label>
          <div>
            <SettingControl id={`kind-opt-${opt.name}`} opt={opt} label={words(opt.name)} value={values[opt.name]} onChange={(v) => onChange(opt.name, v)} />
            {(opt.help || everySetting) && (
              <div className="g-meta">
                {opt.help}
                {everySetting && <code className="flag">{opt.flag}</code>}
              </div>
            )}
          </div>
        </div>
      ))}
    </>
  );
}
