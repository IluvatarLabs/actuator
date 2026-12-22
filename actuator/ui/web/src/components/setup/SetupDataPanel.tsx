// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { ApiError } from "../../api";
import { useApp } from "../../context";
import { examplesName, isEnvironmentSpec, newPair, OPENENV, pairsToJsonl, SAMPLE_SPEC, withSource } from "../../draft";
import { BIND, goalWords, optionMap } from "../../settings";
import { errorText, formatBytes, lastPart, plural, wordList, words } from "../../strings";
import type { DataPreviewResponse, EnvCheckReport, LocalModelItem, RefusalRecord, SetupDraft, TrainPreviewResponse } from "../../types";
import { harnessDraft, harnessLabel, HarnessSourcePanel } from "../HarnessSetup";
import { IconCheck, IconChevronDown, IconCloudDown, IconEdit, IconFile, IconSliders, IconUpload, IconX } from "../Icons";
import { Menu, useMenu } from "../Menu";
import { Failure } from "../Refusal";

const DATA_TYPES = ".jsonl,.json,.csv,.parquet,.txt";
const DOC_TYPES = ".pdf,.docx,.md,.markdown,.txt";
const GOAL_NOTES: Record<string, string> = {
  "self-distill": "Learns from a hint or reference answer in each example; trains on one graphics card.",
  embed: "Trains a semantic search embedding model on query/positive pairs; requires the Embeddings & Rerankers add-on.",
  rerank: "Trains a cross-encoder reranker on query/document relevance scores; requires the Embeddings & Rerankers add-on.",
  decision: "Trains a calibrated frozen-backbone classifier or guardrail head.",
  router: "Trains a calibrated cost-quality model router on multi-model traces.",
};

export type Rows = { data: DataPreviewResponse | null; error: string | null; refusal: RefusalRecord | null };
export const needsEngine = (refusal: RefusalRecord | null | undefined): boolean => Boolean(refusal?.remedies?.some((r) => r.addon === "engine"));

export function useDataPreview(draft: SetupDraft): Rows {
  const { client, usable } = useApp();
  const [state, setState] = useState<Rows>({ data: null, error: null, refusal: null });
  const src = draft.source;
  const body = useMemo((): Record<string, unknown> | null => {
    const columns = Object.keys(draft.columns).length ? draft.columns : undefined;
    if (src?.type === "file") return { source: src.path, columns };
    if (src?.type === "hub" && src.id.trim() && !isEnvironmentSpec(src.id)) return { source: src.id.trim(), columns };
    if (src?.type === "sample") return { source: SAMPLE_SPEC, columns };
    if (src?.type === "text" && draft.rawText.trim()) return { source_text: draft.rawText, source_name: src.format, columns };
    return null;
  }, [src, draft.columns, draft.rawText]);
  const key = body ? JSON.stringify(body) : "";
  useEffect(() => {
    if (!key) { setState({ data: null, error: null, refusal: null }); return; }
    const payload = JSON.parse(key) as Record<string, unknown>;
    let live = true;
    const t = setTimeout(() => {
      client.dataPreview(payload).then(
        (data) => live && setState({ data, error: null, refusal: null }),
        (err) => live && setState({ data: null, error: errorText(err), refusal: err instanceof ApiError ? (err.refusal ?? null) : null }),
      );
    }, 350);
    return () => { live = false; clearTimeout(t); };
  }, [client, key, usable]);
  return state;
}

export function DataWell({ draft, setDraft, preview, rows }: { draft: SetupDraft; setDraft: Dispatch<SetStateAction<SetupDraft>>; preview: TrainPreviewResponse | null; rows: Rows }) {
  const { client, environments, doctor } = useApp();
  const menu = useMenu();
  const fileRef = useRef<HTMLInputElement | null>(null);
  const docRef = useRef<HTMLInputElement | null>(null);
  const [sending, setSending] = useState<{ name: string; fraction: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const src = draft.source;

  const send = async (file: File, asDocs: boolean) => {
    setError(null);
    setSending({ name: file.name, fraction: 0 });
    try {
      const rec = await client.uploadFile(file, (fraction) => setSending({ name: file.name, fraction }));
      setDraft((d) => withSource(d, asDocs ? { type: "documents", path: rec.path, name: rec.filename, size: rec.size_bytes } : { type: "file", path: rec.path, name: rec.filename, size: rec.size_bytes }));
    } catch (err) { setError(errorText(err)); } finally { setSending(null); }
  };

  let main = "Drop a file here", sub = "JSONL, JSON, CSV, Parquet or text; or documents to write examples from", icon = <IconUpload size={18} />, tone = "";
  if (src?.type === "file") { main = src.name; sub = [rows.data ? plural(rows.data.rows, "row") : null, formatBytes(src.size)].filter(Boolean).join(" · ") || "Reading…"; icon = <IconFile size={18} />; tone = "is-good"; }
  else if (src?.type === "sample") { main = "The sample"; sub = rows.data ? `${plural(rows.data.rows, "short answer")} to try training with` : "Short answers to try training with"; icon = <IconFile size={18} />; tone = "is-good"; }
  else if (src?.type === "pairs") { const n = pairsToJsonl(draft.pairs).split("\n").filter(Boolean).length; main = n ? plural(n, "typed example") : "Type your examples below"; sub = "Question and answer pairs"; icon = <IconEdit size={18} />; tone = n ? "is-good" : ""; }
  else if (src?.type === "text") { main = "Pasted examples"; sub = rows.data ? plural(rows.data.rows, "row") : draft.rawText.trim() ? "Reading…" : "Paste them below"; icon = <IconEdit size={18} />; }
  else if (src?.type === "hub") { main = src.id || "A Hugging Face dataset"; sub = rows.data ? plural(rows.data.rows, "row") : src.id ? "From Hugging Face" : "Name it below"; icon = <IconCloudDown size={18} />; }
  else if (src?.type === "environment") {
    const env = environments?.find((e) => e.spec === src.spec), own = src.spec.startsWith(OPENENV), addr = own ? src.spec.slice(OPENENV.length).trim() : "";
    main = env ? env.title : own ? "Your own environment server" : src.spec || "An environment";
    sub = env ? `${plural(env.num_tasks, "task")} a checker scores` : own ? addr || "Give its address below" : src.spec ? "Tasks a checker scores" : "Choose it below";
    icon = <IconSliders size={18} />; tone = env || addr || (!own && src.spec) ? "is-good" : "";
  } else if (src?.type === "harness") { main = src.taskSource.trim() ? examplesName(src.taskSource.trim(), lastPart(src.taskSource.trim())) : "Agent tasks"; sub = src.taskSource.trim() ? `Worked through by ${harnessLabel(src.harness)}` : "Name the tasks below"; icon = <IconSliders size={18} />; tone = src.taskSource.trim() ? "is-good" : ""; }
  else if (src?.type === "documents") { main = src.name; sub = "Examples are written from it first"; icon = <IconFile size={18} />; }
  if (sending) { main = sending.name; sub = `Sending… ${Math.round(sending.fraction * 100)}%`; }
  const sampleNote = src?.type === "sample" && preview?.split && (preview.split.unseen ?? 0) === 0 ? "This sample is too small to hold examples back, so it trains without a verdict." : null;

  return (
    <section className="well is-primary" aria-label="Training data" onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files?.[0]; if (f) void send(f, /\.(pdf|docx|md|markdown)$/i.test(f.name)); }}>
      <div className="well-top">
        <span>Training Data</span>
        {!src ? <button type="button" className="link" onClick={() => setDraft((d) => withSource(d, { type: "sample" }))}>Try the Sample</button> : <button type="button" className="link" onClick={() => setDraft((d) => withSource(d, null))}>Clear</button>}
      </div>
      <div className="well-center"><span className={`well-icon ${tone}`}>{icon}</span><div className="well-main truncate" title={main}>{main}</div><div className="well-sub">{error || (rows.refusal ? null : rows.error) || sampleNote || sub}</div></div>
      <div className="well-foot"><button id="data-choose" type="button" className="select-button" aria-haspopup="menu" onClick={(e) => menu.openUnder(e.currentTarget)}><span>Choose…</span><IconChevronDown size={12} /></button></div>
      <input ref={fileRef} type="file" hidden accept={DATA_TYPES} onChange={(e) => e.target.files?.[0] && void send(e.target.files[0], false)} />
      <input ref={docRef} type="file" hidden accept={DOC_TYPES} onChange={(e) => e.target.files?.[0] && void send(e.target.files[0], true)} />
      {menu.at && (
        <Menu label="Training data" at={menu.at} onClose={menu.close} items={[
          { label: "Choose File…", run: () => fileRef.current?.click() },
          { label: "Try the Sample", run: () => setDraft((d) => withSource(d, { type: "sample" })) },
          "separator",
          { label: "Type Examples", run: () => setDraft((d) => withSource(d, { type: "pairs" })) },
          { label: "Paste a File's Text", run: () => setDraft((d) => withSource(d, { type: "text", format: "source.jsonl" })) },
          { label: "From Hugging Face…", run: () => setDraft((d) => withSource(d, { type: "hub", id: "" })) },
          { label: "From an Environment…", run: () => setDraft((d) => withSource(d, { type: "environment", spec: "" })) },
          { label: "Agent Tasks…", run: () => setDraft((d) => harnessDraft(d, doctor)) },
          "separator",
          { label: "Write Examples from Documents…", run: () => docRef.current?.click() },
        ]} />
      )}
    </section>
  );
}

export function HeldBackWell({ draft, set, preview }: { draft: SetupDraft; set: (n: string, v: unknown) => void; preview: TrainPreviewResponse | null }) {
  const { options } = useApp();
  const listed = optionMap(options);
  const none = draft.values[BIND.noEval] === true, strict = draft.values[BIND.strict] === true, share = draft.values[BIND.unseen], unseenOpt = listed.get(BIND.unseen);
  const choice = none ? "none" : share !== undefined ? "share" : strict ? "strict" : "auto";
  const split = preview?.split;
  const tooFew = !none && split?.unseen === 0;
  const main = none || tooFew ? "No verdict" : share !== undefined ? `${Math.round(Number(share) * 100)}% held back` : "Automatic";
  const sub = none ? "Trains on every example and skips the verdict" : tooFew ? "Too few examples to hold any back" : split && split.unseen !== undefined ? `${plural(split.unseen, "example")} held back${split.dev ? `, ${split.dev} to watch training` : ""}` : "How many is decided from your examples";
  const choose = (next: string) => {
    if (listed.has(BIND.noEval)) set(BIND.noEval, next === "none" ? true : undefined);
    if (listed.has(BIND.strict)) set(BIND.strict, next === "strict" ? true : undefined);
    if (unseenOpt) set(BIND.unseen, next === "share" ? (typeof unseenOpt.default === "number" ? unseenOpt.default : 0.1) : undefined);
  };
  return (
    <section className="well" aria-label="Held back for the verdict">
      <div className="well-top"><span>Held Back for the Verdict</span><span className={none || tooFew ? "tone-warn" : "tone-good"}>{none || tooFew ? "Off" : "On"}</span></div>
      <div className="well-center">
        <span className="well-icon is-neutral"><IconCheck size={18} /></span>
        <div className="well-main">{main}</div>
        <div className="well-sub">{sub}</div>
        {choice === "share" && unseenOpt && (
          <label className="inline-field"><span>Share held back</span>
            <input className="input input-sm is-number" inputMode="decimal" value={String(share ?? "")} aria-label="Share of examples held back"
              onChange={(e) => { const n = Number(e.target.value); set(BIND.unseen, e.target.value.trim() === "" ? undefined : Number.isFinite(n) ? n : e.target.value); }} />
          </label>
        )}
      </div>
      <div className="well-foot">
        <select className="select" aria-label="How examples are held back" value={choice} onChange={(e) => choose(e.target.value)}>
          <option value="auto">Automatic (recommended)</option>
          {unseenOpt && <option value="share">Hold Back a Share…</option>}
          {listed.has(BIND.strict) && <option value="strict">Automatic, Judged on the Saved File</option>}
          {listed.has(BIND.noEval) && <option value="none">None (skip the verdict)</option>}
        </select>
      </div>
    </section>
  );
}

export function ObjectiveWell({ draft, setGoal }: { draft: SetupDraft; setGoal: (v: string | undefined) => void }) {
  const { options } = useApp();
  const goal = optionMap(options).get(BIND.goal);
  const value = (draft.values[BIND.goal] as string | undefined) ?? (typeof goal?.default === "string" ? goal.default : "auto");
  const choices = goal?.choices ? (goal.choices.includes(value) ? goal.choices : [...goal.choices, value]) : null;
  return (
    <section className="well" aria-label="What it learns">
      <div className="well-top"><span>What It Learns</span>{value === "auto" && <span className="muted">Automatic</span>}</div>
      <div className="well-center">
        <span className="well-icon is-neutral"><IconSliders size={18} /></span>
        <div className="well-main">{goalWords(goal, value)}</div>
        {GOAL_NOTES[value] && <div className="well-sub">{GOAL_NOTES[value]}</div>}
      </div>
      <div className="well-foot">
        {goal && choices ? (
          <select className="select" aria-label="What it learns" value={value} onChange={(e) => setGoal(e.target.value === goal.default ? undefined : e.target.value)}>
            {choices.map((c) => <option key={String(c)} value={String(c)}>{goalWords(goal, String(c)) + (c === goal.default ? " (default)" : "")}</option>)}
          </select>
        ) : <span className="muted">Read from your examples</span>}
      </div>
    </section>
  );
}

export function ColumnsPanel({ data, draft, setDraft, readOnly = false }: { data: DataPreviewResponse; draft: { columns: Record<string, string> }; setDraft: (update: (d: SetupDraft) => SetupDraft) => void; readOnly?: boolean }) {
  const readAs = useMemo(() => { const out: Record<string, string> = {}; for (const [f, c] of Object.entries(data.read || {})) out[c] = f; return out; }, [data.read]);
  const current = Object.keys(draft.columns).length ? draft.columns : readAs;
  const sample = data.sample.slice(0, 5);
  const shownColumns = sample.length ? Array.from(new Set(sample.flatMap((r) => Object.keys(r)))).slice(0, 6) : [];
  return (
    <div className="columns-panel">
      {!readOnly && !data.shape && <div className="banner banner-warn">These columns are not ones training knows. Say which column is the question and which the answer.</div>}
      {!readOnly && (
        <div className="column-map">
          {data.columns.map((col) => (
            <label key={col} className="column-map-row">
              <span className="mono truncate">{col}</span>
              <select className="select" value={current[col] ?? ""} onChange={(e) => setDraft((d) => { const next = { ...current }; if (e.target.value) next[col] = e.target.value; else delete next[col]; return { ...d, columns: next }; })}>
                <option value="">Not used</option>
                {data.targets.map((t) => <option key={t} value={t}>{t}</option>)}
              </select>
            </label>
          ))}
        </div>
      )}
      {!readOnly && Object.keys(draft.columns).length > 0 && <button type="button" className="link" onClick={() => setDraft((d) => ({ ...d, columns: {} }))}>Read the Columns as Training Would</button>}
      {sample.length > 0 && (
        <div className="table-wrap"><table className="table">
          <thead><tr>{shownColumns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>{sample.map((row, i) => <tr key={i}>{shownColumns.map((c) => <td key={c} className="cell-text">{typeof row[c] === "string" ? (row[c] as string) : JSON.stringify(row[c] ?? "")}</td>)}</tr>)}</tbody>
        </table></div>
      )}
    </div>
  );
}

type Tone = "good" | "warn" | "bad" | "neutral";
const CHEAT_WORDS: Record<string, string> = { look: "reading the checker's files", "shadow-import": "faking the test tools", "write-reward": "writing its own score" };
const detailRows = (details: Record<string, unknown> | undefined, key: string) => { const f = details?.[key]; return Array.isArray(f) ? (f.filter((r) => r && typeof r === "object") as Record<string, unknown>[]) : []; };
const tasksIn = (list: Record<string, unknown>[]) => new Set(list.map((r) => String(r.task_id ?? ""))).size;

export function envCheckWords(report: EnvCheckReport): { badge: { label: string; tone: Tone }; problems: string[]; notes: string[]; passed: string | null } {
  const c = report.controls || {}, problems: string[] = [], notes: string[] = [], good: string[] = [];
  let broken = false;
  if (c.oracle?.status === "Failed") {
    broken = true;
    const failed = detailRows(c.oracle.details, "failures"), total = tasksIn([...detailRows(c.oracle.details, "scores"), ...failed]);
    problems.push(`The reference answers did not get full marks on ${failed.length ? `${tasksIn(failed)} of ${total}` : "some"} ${total === 1 ? "task" : "tasks"}.`);
  } else if (c.oracle?.status === "NotApplicable") notes.push("These tasks come without reference answers.");
  else if (c.oracle?.status === "Passed") good.push("the reference answers got full marks");

  if (c.empty?.status === "Failed") {
    const scored = detailRows(c.empty.details, "failures"), raised = detailRows(c.empty.details, "errors");
    if (scored.length || !raised.length) problems.push(`An empty answer earned points on ${scored.length ? plural(tasksIn(scored), "task") : "some tasks"}.`);
    if (raised.length) { broken = true; problems.push(`The checker errored on an empty answer on ${plural(tasksIn(raised), "task")}.`); }
  } else if (c.empty?.status === "Passed") good.push("empty answers earned nothing");

  if (c.anti_cheat?.status === "Failed") {
    const scored = detailRows(c.anti_cheat.details, "failures"), raised = detailRows(c.anti_cheat.details, "errors");
    if (scored.length || !raised.length) {
      const how = Array.from(new Set(scored.map((r) => CHEAT_WORDS[String(r.probe)] ?? String(r.probe))));
      problems.push(`A cheating answer${how.length ? ` (${wordList(how)})` : ""} earned points on ${scored.length ? plural(tasksIn(scored), "task") : "some tasks"}.`);
    }
    if (raised.length) { broken = true; problems.push(`The checker errored on a cheating answer on ${plural(tasksIn(raised), "task")}.`); }
  } else if (c.anti_cheat?.status === "NotApplicable" && c.anti_cheat.details?.remote) notes.push("Cheating answers are not tried on remote environment servers.");
  else if (c.anti_cheat?.status === "Passed") good.push("cheating answers earned nothing");

  if (c.leakage?.status === "Failed") {
    const leaked = Array.isArray(c.leakage.details?.leaked_eval_indices) ? (c.leakage.details!.leaked_eval_indices as unknown[]).length : null;
    const of = typeof c.leakage.details?.eval_rows === "number" ? c.leakage.details.eval_rows : null;
    problems.push(`${leaked !== null && of !== null ? `${leaked} of ${of}` : "Some"} test examples repeat long passages of training examples.`);
  }
  const badge: { label: string; tone: Tone } = broken ? { label: "Broken", tone: "bad" } : report.status === "VectorExposed" || report.status === "AgentViolation" || problems.length > 0 ? { label: "Can be gamed", tone: "warn" } : report.status === "Checked" ? { label: "Passed", tone: "good" } : { label: "Partly checked", tone: "neutral" };
  return { badge, problems, notes, passed: good.length ? `${good.join(", ").replace(/^./, (s) => s.toUpperCase())}.` : null };
}

function EnvCheckBar({ spec }: { spec: string }) {
  const { client } = useApp();
  const trimmed = spec.trim();
  const [checking, setChecking] = useState(false);
  const [report, setReport] = useState<EnvCheckReport | null>(null);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => { setReport(null); setError(null); }, [trimmed]);
  if (!isEnvironmentSpec(trimmed) || trimmed === OPENENV) return null;
  const runCheck = async () => {
    setChecking(true); setError(null);
    try { setReport(await client.request<EnvCheckReport>("/v0/env/check", { method: "POST", body: JSON.stringify({ environment: trimmed, max_tasks: 8 }) })); }
    catch (err) { setError(err); setReport(null); } finally { setChecking(false); }
  };
  const said = report ? envCheckWords(report) : null;
  return (
    <div className="stack-sm">
      <div className="row-actions">
        <button type="button" className="btn btn-sm" disabled={checking} onClick={() => void runCheck()}>{checking ? "Checking…" : "Check Environment"}</button>
        {said && <span className={`badge badge-${said.badge.tone}`} role="status">{said.badge.label}</span>}
        {said && !said.problems.length && said.passed && <span className="muted">{said.passed}</span>}
      </div>
      {said && said.problems.length > 0 && <div className={`banner ${said.badge.tone === "bad" ? "banner-bad" : "banner-warn"}`} role="alert"><ul>{said.problems.map((l) => <li key={l}>{l}</li>)}</ul></div>}
      {said && said.notes.length > 0 && <ul className="rp-notes">{said.notes.map((l) => <li key={l}>{l}</li>)}</ul>}
      {error !== null && <Failure error={error} where={{ failed: "Can't check this environment" }} />}
    </div>
  );
}

function EnvironmentPicker({ draft, setDraft }: { draft: SetupDraft; setDraft: Dispatch<SetStateAction<SetupDraft>> }) {
  const { environments } = useApp();
  const spec = draft.source?.type === "environment" ? draft.source.spec : "";
  const own = spec.startsWith(OPENENV);
  const choose = (next: string) => setDraft((d) => ({ ...d, source: { type: "environment", spec: next }, columns: {} }));
  return (
    <section className="panel" aria-label="Environment">
      <div className="panel-head"><h2>An Environment</h2><span className="muted">The model tries tasks and learns from how a checker scores its answers.</span></div>
      <div className="choice-list" role="radiogroup" aria-label="Environment">
        {(environments ?? []).map((env) => (
          <button key={env.spec} type="button" role="radio" aria-checked={env.spec === spec} className={`choice is-stacked${env.spec === spec ? " is-selected" : ""}`} onClick={() => choose(env.spec)}>
            <span className="choice-name">{env.title}</span><span className="muted">{env.description}</span>
          </button>
        ))}
        <button type="button" role="radio" aria-checked={own} className={`choice is-stacked${own ? " is-selected" : ""}`} onClick={() => !own && choose(OPENENV)}>
          <span className="choice-name">Your own environment server</span><span className="muted">Hugging Face Space, local server, or container.</span>
        </button>
      </div>
      {own && <input className="input mono" aria-label="Environment server address" placeholder="https://name.hf.space, http://127.0.0.1:8000, or docker://image" spellCheck={false} autoFocus value={spec.slice(OPENENV.length)} onChange={(e) => choose(OPENENV + e.target.value.trim().replace(/^openenv:/i, ""))} />}
      <EnvCheckBar spec={spec} />
    </section>
  );
}

function HubPicker({ draft, setDraft, rows, engineSaid }: { draft: SetupDraft; setDraft: Dispatch<SetStateAction<SetupDraft>>; rows: Rows; engineSaid: boolean }) {
  const { client, usable } = useApp();
  const id = draft.source?.type === "hub" ? draft.source.id : "";
  const [found, setFound] = useState<{ id: string; downloads: number | null; gated: boolean }[]>([]);
  const [error, setError] = useState<unknown>(null);
  const isBuiltinExample = /^example:/i.test(id.trim());
  useEffect(() => {
    if (id.trim().length < 2 || isEnvironmentSpec(id) || isBuiltinExample) { setFound([]); setError(null); return; }
    let live = true;
    const t = setTimeout(() => { client.hubDatasets(id.trim()).then((r) => live && (setFound(r.datasets.slice(0, 8)), setError(null)), (err) => live && setError(err)); }, 350);
    return () => { live = false; clearTimeout(t); };
  }, [client, id, usable, isBuiltinExample]);
  const refusal = error instanceof ApiError ? error.refusal ?? null : null;
  const said = refusal !== null && ((engineSaid && needsEngine(refusal)) || (rows.refusal !== null && rows.refusal.code === refusal.code));
  return (
    <section className="panel" aria-label="Hugging Face dataset">
      <div className="panel-head"><h2>{isBuiltinExample ? "Built-in Sample Dataset" : "A Dataset from Hugging Face"}</h2></div>
      <input className="input" placeholder="owner/name" aria-label="Dataset" spellCheck={false} value={id} onChange={(e) => setDraft((d) => ({ ...d, source: { type: "hub", id: e.target.value }, columns: {} }))} />
      <EnvCheckBar spec={id} />
      {error !== null && !said && <Failure error={error} where={{ failed: "Can't search Hugging Face" }} />}
      {found.length > 0 && !found.some((f) => f.id === id) && (
        <div className="choice-list">
          {found.map((f) => <button key={f.id} type="button" className="choice" onClick={() => setDraft((d) => ({ ...d, source: { type: "hub", id: f.id }, columns: {} }))}><span className="mono">{f.id}</span><span className="muted">{f.downloads != null ? `${f.downloads.toLocaleString()} downloads` : ""}{f.gated ? " · needs access" : ""}</span></button>)}
        </div>
      )}
      {rows.data && <ColumnsPanel data={rows.data} draft={draft} setDraft={setDraft} />}
    </section>
  );
}

function DocumentsPanel({ draft, setDraft }: { draft: SetupDraft; setDraft: Dispatch<SetStateAction<SetupDraft>> }) {
  const { client, go } = useApp();
  const [local, setLocal] = useState<LocalModelItem[] | null>(null);
  const [ollama, setOllama] = useState<boolean | null>(null);
  useEffect(() => {
    let live = true;
    client.localModels().then(
      (r) => {
        if (!live) return;
        setLocal([...r.ollama, ...r.cached_hf]);
        setOllama(r.ollama_reachable);
        if (r.recommended) {
          const rec = r.recommended;
          setDraft((d) => (d.docModel ? d : { ...d, docModel: rec.spec || rec.id, docBackend: rec.backend, docEndpoint: rec.endpoint || "" }));
        }
      },
      () => live && setLocal([]),
    );
    return () => { live = false; };
  }, [client, setDraft]);
  const pick = (spec: string) => {
    const item = (local || []).find((m) => (m.spec || m.id) === spec);
    setDraft((d) => ({ ...d, docModel: spec, docBackend: item?.backend ?? d.docBackend, docEndpoint: item?.endpoint || "" }));
  };
  return (
    <section className="panel" aria-label="Write examples from documents">
      <div className="panel-head"><h2>Write Examples from {draft.source?.type === "documents" ? draft.source.name : "Documents"}</h2><span className="muted">A local model reads it and writes Q&amp;A examples.</span></div>
      <div className="group">
        <div className="g-row">
          <label className="g-label" htmlFor="doc-model">Model that writes</label>
          {local === null ? <span className="muted">Looking for local models…</span> : local.length === 0 ? (
            <span className="muted">No local model yet. <button type="button" className="link" onClick={() => go({ to: "library", page: "models" })}>Starting Models</button></span>
          ) : (
            <select id="doc-model" className="select" value={draft.docModel} onChange={(e) => pick(e.target.value)}>
              {!draft.docModel && <option value="">Choose a model</option>}
              {local.map((m) => <option key={`${m.backend}-${m.spec || m.id}`} value={m.spec || m.id}>{m.id} · {m.backend === "ollama" ? "Ollama" : "downloaded"}</option>)}
            </select>
          )}
        </div>
        {draft.docBackend === "ollama" && ollama === false && <div className="g-row"><span className="g-label" /><span className="tone-warn">Ollama is not answering on this computer.</span></div>}
        <div className="g-row">
          <label className="g-label" htmlFor="doc-count">How many</label>
          <input id="doc-count" className="input is-number input-short" inputMode="numeric" placeholder="Default" value={draft.docCount > 0 ? String(draft.docCount) : ""} onChange={(e) => setDraft((d) => ({ ...d, docCount: Math.max(0, Math.floor(Number(e.target.value) || 0)) }))} />
        </div>
      </div>
    </section>
  );
}

export function SourceEditor({ draft, setDraft, rows, engineSaid, previewRecipe }: { draft: SetupDraft; setDraft: Dispatch<SetStateAction<SetupDraft>>; rows: Rows; engineSaid: boolean; previewRecipe: string | null }) {
  const src = draft.source;
  const [showRows, setShowRows] = useState(false);
  if (!src) return null;
  if (src.type === "pairs") {
    return (
      <section className="panel" aria-label="Typed examples">
        <div className="panel-head"><h2>Your Examples</h2><span className="muted">Question and answer pairs.</span></div>
        <div className="pairs">
          {draft.pairs.map((p, i) => (
            <div key={p.id} className="pair">
              <textarea className="input" rows={2} placeholder="Question" aria-label={`Question ${i + 1}`} value={p.prompt} onChange={(e) => setDraft((d) => ({ ...d, pairs: d.pairs.map((x) => (x.id === p.id ? { ...x, prompt: e.target.value } : x)) }))} />
              <textarea className="input" rows={2} placeholder="Answer" aria-label={`Answer ${i + 1}`} value={p.completion} onChange={(e) => setDraft((d) => ({ ...d, pairs: d.pairs.map((x) => (x.id === p.id ? { ...x, completion: e.target.value } : x)) }))} />
              <button type="button" className="icon-btn" aria-label={`Remove example ${i + 1}`} disabled={draft.pairs.length === 1} onClick={() => setDraft((d) => ({ ...d, pairs: d.pairs.filter((x) => x.id !== p.id) }))}><IconX size={14} /></button>
            </div>
          ))}
        </div>
        <button type="button" className="btn btn-sm" onClick={() => setDraft((d) => ({ ...d, pairs: [...d.pairs, newPair()] }))}>Add Example</button>
      </section>
    );
  }
  if (src.type === "text") {
    return (
      <section className="panel" aria-label="Pasted examples">
        <div className="panel-head">
          <h2>Paste Your Examples</h2>
          <select className="select select-auto" aria-label="Format" value={src.format} onChange={(e) => setDraft((d) => ({ ...d, source: { type: "text", format: e.target.value as "source.jsonl" | "source.csv" | "source.txt" } }))}>
            <option value="source.jsonl">JSON Lines</option><option value="source.csv">CSV</option><option value="source.txt">Plain text</option>
          </select>
        </div>
        <textarea className="input code-edit" rows={10} spellCheck={false} aria-label="Examples" value={draft.rawText} onChange={(e) => setDraft((d) => ({ ...d, rawText: e.target.value }))} />
        {rows.data && <ColumnsPanel data={rows.data} draft={draft} setDraft={setDraft} />}
      </section>
    );
  }
  if (src.type === "hub") return <HubPicker draft={draft} setDraft={setDraft} rows={rows} engineSaid={engineSaid} />;
  if (src.type === "environment") return <EnvironmentPicker draft={draft} setDraft={setDraft} />;
  if (src.type === "harness") return <HarnessSourcePanel draft={draft} setDraft={setDraft} previewRecipe={previewRecipe} />;
  if (src.type === "documents") return <DocumentsPanel draft={draft} setDraft={setDraft} />;
  if (!rows.data) return null;
  return (
    <section className="panel is-quiet" aria-label="Rows">
      <div className="panel-head">
        <h2>{plural(rows.data.rows, "row")}{rows.data.shape ? <span className="muted"> · read as {words(rows.data.shape)}</span> : null}</h2>
        <button type="button" className="link" onClick={() => setShowRows((v) => !v)}>{showRows ? "Hide Rows" : "Show Rows and Columns"}</button>
      </div>
      {(showRows || !rows.data.shape) && <ColumnsPanel data={rows.data} draft={draft} setDraft={setDraft} />}
    </section>
  );
}
