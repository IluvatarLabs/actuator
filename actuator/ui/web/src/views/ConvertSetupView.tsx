// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useRef, useState } from "react";
import { useApp, usePrimary } from "../context";
import { KindOptionRows, useKindOptions } from "../components/KindOptions";
import { Failure, focusWhenShown, Refusal } from "../components/Refusal";
import { CONVERT_STAGE_WORDS } from "../run";
import { listedValues, optionMap, showValue } from "../settings";
import { convertNote } from "../components/Sidebar";
import { formatFactor, formatNumber, tokenWords, words } from "../strings";
import type { ConvertPlanResponse, RemedyItem } from "../types";
import { ExamplesFile } from "./KindSetupView";

/** What the setup is called and says, here and in New Run's menu. */
export const CONVERT_TITLE = "Convert for Long Context";
const ABOUT = "Rebuilds a model so long conversations need several times less memory, then checks it still chats like the original and remembers what it reads.";

/** Each preset in the person's words (what it adds, never a promise about the result); its token
 * budget is the server's (`choice_words`). */
const PRESETS: Record<string, string> = {
  standard: "The token budget of published conversions.",
  thorough: "The same, then a long round of practice on chat replies.",
};

/** The settings the screen shows its own way, or that a new conversion never takes (it always has
 * a folder of its own, so there is nothing to resume yet). */
const OWN = ["model", "preset", "data", "resume"];

/** Where the memory the plan was weighed against is, by its device. */
function memoryHere(device: string): string {
  if (device.startsWith("cuda")) return "free on this graphics card";
  if (device.startsWith("mps")) return "room for it on this Mac";
  return "in this computer";
}

/** A lighter setting the conversion's own memory refusal names, as its button and what it costs
 * (the conversion's own words for each). A pass size is one number, the largest that fits on this
 * device, or `0` to leave the size to Actuator when no fixed size fits or none was named. */
const LIGHTER: Record<string, (value: unknown) => { label: string; cost: string } | null> = {
  stage2_mode: () => ({ label: "Train Only the New Layers in Stage 2", cost: "Training only the new layers in stage 2 uses less memory, at some cost in quality." }),
  chat_tokens: () => ({ label: "Skip the Chat Stage", cost: "Skipping the chat stage leaves the conversion as the standard size, with no closing practice on chat replies." }),
  micro_batch: (value) =>
    Number(value) > 0
      ? { label: `Smaller Passes: ${showValue(value)} Texts at a Time`, cost: `Each pass then reads at most ${showValue(value)} texts at once. That takes less memory and can be slower.` }
      : { label: "Let Actuator Choose What Fits in Memory", cost: "Left to Actuator, each pass takes the most texts that fit in memory." },
};

/** The lengths of text the passkey check will use, as a range: "2,048 to 32,768 tokens". */
function lengthWords(lengths: unknown): string | null {
  const numbers = (Array.isArray(lengths) ? lengths : []).filter((n): n is number => typeof n === "number" && n > 0);
  if (numbers.length === 0) return null;
  const low = Math.min(...numbers);
  const high = Math.max(...numbers);
  return low === high ? `${formatNumber(low)} tokens` : `${formatNumber(low)} to ${formatNumber(high)} tokens`;
}

/** The setup for a conversion: the model, how thorough, your own examples, everything else under
 * Advanced; the conversion's own dry run says what it will do here, or why it would not start. */
export function ConvertSetupView({ project: initialProject }: { project: string | null }) {
  const { client, catalog, doctor, usable, go, upsertJob, everySetting } = useApp();
  const { options, error: optionsError } = useKindOptions("convert");
  const listed = optionMap(options);
  const presetOpt = listed.get("preset") ?? null;
  const [project, setProject] = useState(initialProject ?? "");
  const [model, setModel] = useState("");
  const [examples, setExamples] = useState<{ path: string; name: string; size: number } | null>(null);
  const [values, setValues] = useState<Record<string, unknown>>({});
  const [advanced, setAdvanced] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const modelRef = useRef<HTMLInputElement | null>(null);
  useEffect(() => setError(null), [usable]);

  const preset = typeof values.preset === "string" ? values.preset : String(presetOpt?.default ?? "standard");
  const settings = listedValues({ ...values, ...(examples ? { data: examples.path } : {}) }, options);
  const body: Record<string, unknown> | null = model.trim() && options ? { kind: "convert", model: model.trim(), ...settings } : null;
  const bodyKey = body ? JSON.stringify(body) : null;

  // The conversion's own dry run for what is set up, once typing pauses: what it will do here, or why not.
  const [check, setCheck] = useState<{ key: string; result: ConvertPlanResponse | null; error: unknown } | null>(null);
  useEffect(() => {
    if (!bodyKey) {
      setCheck(null);
      return;
    }
    const ctrl = new AbortController();
    const timer = setTimeout(() => {
      client.convertPlan(JSON.parse(bodyKey) as Record<string, unknown>, ctrl.signal).then(
        (result) => setCheck({ key: bodyKey, result, error: null }),
        (err) => !ctrl.signal.aborted && setCheck({ key: bodyKey, result: null, error: err }),
      );
    }, 700);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [client, bodyKey, usable]);
  const current = check && check.key === bodyKey ? check : null;
  const plan = current?.result?.plan ?? null;
  const refused = current?.result?.refused ?? null;

  const start = async () => {
    if (!body) return;
    setBusy(true);
    setError(null);
    try {
      const created = await client.createJob({ ...body, ...(project.trim() ? { project: project.trim() } : {}) });
      upsertJob(created);
      go({ to: "run", jobId: created.id, stage: "training" });
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };
  const missing = !model.trim() ? "Name the model to convert." : null;
  usePrimary(
    "Start Converting",
    start,
    missing ||
      (refused ? "It can't start as set up: see why above." : null) ||
      (current?.error != null ? "Can't check this conversion: see why above." : null) ||
      (busy ? "Starting…" : null),
  );

  const act = (remedy: RemedyItem) => (remedy.choose === "model" ? () => (modelRef.current?.select(), focusWhenShown("convert-model")) : null);
  const lighter = (refused?.remedies || []).flatMap((r) => Object.entries(r.set || {}));
  const note = convertNote(doctor);
  const stagesWord = useMemo(() => (plan ? plan.stages.reduce((sum, s) => sum + s.tokens, 0) : null), [plan]);

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>{CONVERT_TITLE}</h1>
          <p className="subline">{ABOUT}</p>
        </div>
      </header>

      {note && (
        <div className="banner banner-warn" role="note">
          {note}
        </div>
      )}

      <div className="section-head">
        <h2>Model and Settings</h2>
        <div className="seg" role="radiogroup" aria-label="How much to show">
          <button type="button" role="radio" aria-checked={!advanced} className={!advanced ? "is-active" : ""} onClick={() => setAdvanced(false)}>
            Basic
          </button>
          <button type="button" role="radio" aria-checked={advanced} className={advanced ? "is-active" : ""} onClick={() => setAdvanced(true)}>
            Advanced
          </button>
        </div>
      </div>
      <div className="group">
        <div className="g-row">
          <label className="g-label" htmlFor="convert-project">
            Project
          </label>
          <input id="convert-project" className="input" maxLength={80} placeholder="Named after the model" value={project} onChange={(e) => setProject(e.target.value)} />
        </div>
        <div className="g-row">
          <label className="g-label" htmlFor="convert-model">
            Model
          </label>
          <div>
            <input
              id="convert-model"
              ref={modelRef}
              className="input mono"
              list="convert-models"
              spellCheck={false}
              placeholder="owner/name, or a model folder"
              value={model}
              onChange={(e) => setModel(e.target.value)}
            />
            <div className="g-meta">A model on Hugging Face or this computer, in full precision (not 4-bit or 8-bit).</div>
          </div>
          <datalist id="convert-models">
            {(catalog?.models || []).map((m) => (
              <option key={m.id} value={m.id} />
            ))}
          </datalist>
        </div>
        {presetOpt?.choices && (
          <div className="g-row">
            <span className="g-label">How thorough</span>
            <div>
              <div className="seg" role="radiogroup" aria-label="How thorough">
                {presetOpt.choices.map((c) => (
                  <button
                    key={c}
                    type="button"
                    role="radio"
                    aria-checked={preset === c}
                    className={preset === c ? "is-active" : ""}
                    onClick={() => setValues((x) => ({ ...x, preset: c === presetOpt.default ? undefined : c }))}
                  >
                    {words(String(c))}
                  </button>
                ))}
              </div>
              <div className="g-meta">
                {[presetOpt.choice_words?.[preset] ? `${presetOpt.choice_words[preset][0].toUpperCase()}${presetOpt.choice_words[preset].slice(1)}.` : null, PRESETS[preset] ?? null]
                  .filter(Boolean)
                  .join(" ")}
                {everySetting && <code className="flag">{presetOpt.flag}</code>}
              </div>
            </div>
          </div>
        )}
        {listed.has("data") && (
          <ExamplesFile
            label="Your examples"
            value={examples}
            onValue={setExamples}
            note="Optional. It is judged against the original on these too; doing worse on them holds the model back."
          />
        )}
        {advanced && options && <KindOptionRows kind="convert" options={options} values={values} onChange={(name, v) => setValues((x) => ({ ...x, [name]: v }))} skip={OWN} />}
      </div>
      {optionsError && <div className="banner banner-bad">{optionsError}</div>}

      {body && (
        <section className="panel stack" aria-label="What it will do here" aria-busy={!current}>
          <div className="panel-head">
            <h2>What It Will Do Here</h2>
            {!current && <span className="muted">Checking…</span>}
          </div>
          {refused && (
            <Refusal record={refused} where="start" act={act}>
              {lighter.length > 0 && (
                <>
                  <div className="refusal-actions">
                    {lighter.map(([name, value]) => (
                      <button key={name} type="button" className="btn btn-sm" onClick={() => setValues((x) => ({ ...x, [name]: value }))}>
                        {LIGHTER[name]?.(value)?.label ?? `Set ${words(name)} to ${showValue(value)}`}
                      </button>
                    ))}
                  </div>
                  <p className="muted">{lighter.map(([name, value]) => LIGHTER[name]?.(value)?.cost).filter(Boolean).join(" ")}</p>
                </>
              )}
            </Refusal>
          )}
          {current?.error != null && <Failure error={current.error} where={{ failed: "Can't check this conversion" }} />}
          {plan && (
            <div className="group">
              <div className="g-row">
                <span className="g-label">Layers</span>
                <span>
                  Rebuilds {plan.num_linear_attention_layers} of its {plan.num_layers} layers and keeps {plan.num_full_attention_layers} as they are
                  {plan.kv_cache_reduction_factor ? `, so a long conversation needs about ${formatFactor(plan.kv_cache_reduction_factor)} less memory.` : "."}
                </span>
              </div>
              <div className="g-row">
                <span className="g-label">Stages</span>
                <div>
                  {plan.stages.length === 0 ? (
                    <span>None: every stage was given 0 tokens.</span>
                  ) : (
                    <ol className="plain-list">
                      {plan.stages.map((s) => (
                        <li key={s.stage}>
                          {CONVERT_STAGE_WORDS[s.stage] ?? words(s.stage)} · {tokenWords(s.tokens)} tokens
                        </li>
                      ))}
                    </ol>
                  )}
                  {stagesWord !== null && plan.stages.length > 1 && <div className="g-meta">{tokenWords(stagesWord)} tokens of text in all, read from Hugging Face as it trains.</div>}
                </div>
              </div>
              <div className="g-row">
                <span className="g-label">Memory</span>
                <span>
                  About {formatNumber(plan.memory.peak_gib)} GiB at its peak
                  {plan.free_gib != null ? `, with ${formatNumber(plan.free_gib)} GiB ${memoryHere(plan.device)}` : ""}.
                </span>
              </div>
              <div className="g-row">
                <span className="g-label">Time</span>
                <span>Unknown until it starts: it measures its own speed on this computer and then says how long is left. You can pause or cancel it once it has begun.</span>
              </div>
              <div className="g-row">
                <span className="g-label">Then</span>
                <span>
                  It checks that it still chats like the original{typeof plan.checks?.chat_check_prompts === "number" ? ` on ${plan.checks.chat_check_prompts} held-back conversations` : ""}, finds a number hidden in long texts
                  {lengthWords(plan.checks?.passkey_lengths) ? ` (${lengthWords(plan.checks?.passkey_lengths)})` : ""} as well as the original does, and still answers in the form a question asks for
                  {examples ? ", and that it does no worse than the original on your examples" : ""}. If a check fails, the model is kept but not offered for export.
                </span>
              </div>
            </div>
          )}
          {everySetting && current?.result?.command && <pre className="code code-under">{current.result.command}</pre>}
        </section>
      )}

      {missing && <p className="muted note">{missing}</p>}
      {error !== null && <Failure error={error} where="start" />}
    </div>
  );
}
