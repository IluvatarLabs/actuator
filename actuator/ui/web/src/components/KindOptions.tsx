// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useState } from "react";
import { useApp } from "../context";
import { isSetting, optionHelp, optionLabel } from "../settings";
import { errorText } from "../strings";
import type { ProvidersClisResponse, TrainOption } from "../types";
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
  /** The kind of job: the same flag can mean something else than it does in training. */
  kind?: string;
  options: TrainOption[];
  values: Record<string, unknown>;
  onChange: (name: string, value: unknown) => void;
  /** Names a screen already shows its own way (the run, the model, the file). */
  skip?: string[];
  /** A setting's name and help in the screen's own words, in place of the server's. */
  plain?: Record<string, { label: string; help: string }>;
}

/** Every listed setting as a row: its name in words, its control, and what it does under it, in the
 * setup pages' own words (`plain`, then `settings.ts`); the command line's help only where none is written. */
export function KindOptionRows({ kind, options, values, onChange, skip = [], plain = {} }: KindOptionRowsProps) {
  const { client, everySetting, settings } = useApp();
  const allowVocabTrim = settings?.allow_vocab_trim?.value === true;
  const shown = options.filter(
    (o) => isSetting(o) && !skip.includes(o.name) && (o.name !== "trim_vocab" || allowVocabTrim),
  );
  const hasJudgeField = shown.some((o) => o.name === "judge" || o.name === "topic_scorer");
  const [providers, setProviders] = useState<ProvidersClisResponse | null>(null);
  useEffect(() => {
    if (!hasJudgeField) return;
    let live = true;
    client.providersClis().then(
      (p) => live && setProviders(p),
      () => {},
    );
    return () => {
      live = false;
    };
  }, [client, hasJudgeField]);
  if (shown.length === 0) return null;
  const judgeDatalistId = hasJudgeField ? `judge-providers-${kind ?? "job"}` : undefined;
  return (
    <>
      {judgeDatalistId && providers && (
        <datalist id={judgeDatalistId}>
          {providers.clis
            .filter((c) => (c.usable !== undefined ? c.usable : c.available && c.isolated === true))
            .map((c) => (
              <option key={c.id} value={c.spec}>
                {c.name} (Local CLI)
              </option>
            ))}
          {providers.local_models.map((m) => (
            <option key={m.id} value={m.spec}>
              {m.name}
            </option>
          ))}
          {providers.api_providers
            .filter((p) => p.configured)
            .map((p) => (
              <option key={p.id} value={p.spec ?? p.spec_prefix}>
                {p.name} (API configured)
              </option>
            ))}
        </datalist>
      )}
      {shown.map((opt) => {
        const label = plain[opt.name]?.label ?? optionLabel(opt, kind);
        const help =
          plain[opt.name]?.help ??
          (opt.name === "trim_vocab"
            ? "Drops unused words from the model's vocabulary to make a smaller file; removed words cannot be generated on unrelated topics."
            : optionHelp(opt, kind));
        const listId =
          opt.name === "judge" || opt.name === "topic_scorer" ? judgeDatalistId : undefined;
        return (
          <div key={opt.name} className="g-row">
            <label className="g-label" htmlFor={`kind-opt-${opt.name}`}>
              {label}
            </label>
            <div>
              <SettingControl
                id={`kind-opt-${opt.name}`}
                opt={opt}
                label={label}
                value={values[opt.name]}
                onChange={(v) => onChange(opt.name, v)}
                listId={listId}
              />
              {(help || everySetting) && (
                <div className="g-meta">
                  {help}
                  {everySetting && <code className="flag">{opt.flag}</code>}
                </div>
              )}
            </div>
          </div>
        );
      })}
    </>
  );
}
